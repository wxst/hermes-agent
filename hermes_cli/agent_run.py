"""Persistent runner control CLI for remote agent orchestration.

Phase 1 MVP: durable run state, append-only events, file locks, and local
control commands.  It intentionally does not execute Codex/Claude, deploy,
perform DB migrations, or push Git in this phase.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import hmac
import json
import os
import re
import stat
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from hermes_constants import get_hermes_home

TERMINAL_STAGES = {
    "DONE",
    "FAILED",
    "FAILED_DEPLOY",
    "ROLLED_BACK",
    "ABORTED_BY_POLICY",
    "ABORTED_BY_USER",
    "CANCELLED",
}

RUNNER_STALE_STAGE = "RUNNER_STALE"

SAFE_STAGE_TRANSITIONS = {
    "pause": "PAUSED",
    "continue": "BRIEF_READY",
    "abort": "ABORTED_BY_USER",
}

BLOCKED_OPERATIONS = {
    "deploy",
    "db_migration",
    "dependency_change",
    "git_push",
    "git_force_push",
    "read_secret",
    "shell",
}

PATH_SCOPED_ALLOWED_OPERATIONS = {
    "write_file",
    "read_file",
    "append_log",
    "write_artifact",
}

DEFAULT_BLOCKED_PATHS = [".env", ".ssh", "id_rsa", "auth.json", "keyring", "browser", "cookies"]
DEFAULT_BLOCKED_NETWORKS = ["10.0.10.188:5432", "10.0.10.1", "10.0.10.6:9119"]
SECRET_PATTERNS = [
    ("openai_api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("generic_assignment_secret", re.compile(r"(?i)\b[A-Z0-9_-]*(api[_-]?key|token|secret|password)\s*=\s*[^\s]+")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]
DEPENDENCY_PATTERNS = [
    ("dependency_lockfile", re.compile(r"\b(package-lock\.json|pnpm-lock\.yaml|yarn\.lock|poetry\.lock|uv\.lock)\b")),
    ("install_script", re.compile(r"(?i)\b(postinstall|preinstall|curl\s+[^\n|]+\|\s*(sh|bash)|wget\s+[^\n|]+\|\s*(sh|bash))\b")),
    ("binary_download", re.compile(r"(?i)\b(download|binary|\.tar\.gz|\.zip|\.deb|\.rpm)\b")),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slugify(value: str, *, default: str = "run") -> str:
    """Convert external input into a path/branch-safe slug."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (value or "").strip()).strip(".-_")
    slug = re.sub(r"-+", "-", slug)
    return (slug or default)[:80]


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        dir_fd = os.open(str(path.parent), os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def append_jsonl(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, sort_keys=True))
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())


def is_relative_to_path(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_regular_file_no_symlink(path: Path, resolved_path: Path, *, label: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise SystemExit(f"{label} missing, symlink, or not readable: {path}") from exc
    try:
        fd_stat = os.fstat(fd)
        if not stat.S_ISREG(fd_stat.st_mode):
            raise SystemExit(f"{label} missing or not a file: {resolved_path}")
        try:
            path_stat = os.stat(resolved_path, follow_symlinks=True)
        except OSError as exc:
            raise SystemExit(f"{label} missing or not readable: {resolved_path}") from exc
        if (fd_stat.st_dev, fd_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
            raise SystemExit(f"{label} changed while opening: {resolved_path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def sha256_json(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def canonical_agent_plan_for_hash(plan: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in plan.items() if k not in {"plan_sha256", "planned_at"}}


def agent_plan_sha256(plan: dict[str, Any]) -> str:
    return sha256_json(canonical_agent_plan_for_hash(plan))


def _normalize_diff_path(raw_path: str) -> str | None:
    path = raw_path.strip()
    if not path or path == "/dev/null":
        return None
    if path.startswith("a/") or path.startswith("b/"):
        path = path[2:]
    path = path.strip()
    if not path or path == "/dev/null":
        return None
    return path


def parse_unified_diff(patch_text: str) -> dict[str, Any]:
    changed_files: list[str] = []
    seen: set[str] = set()
    added_lines = 0
    deleted_lines = 0
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                current_file = _normalize_diff_path(parts[3])
                if current_file and current_file not in seen:
                    seen.add(current_file)
                    changed_files.append(current_file)
            continue
        if line.startswith("+++ "):
            candidate = _normalize_diff_path(line[4:])
            if candidate and candidate not in seen:
                seen.add(candidate)
                changed_files.append(candidate)
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added_lines += 1
            continue
        if line.startswith("-") and not line.startswith("---"):
            deleted_lines += 1
            continue
    return {
        "changed_files": changed_files,
        "diff_stats": {
            "files_changed": len(changed_files),
            "added_lines": added_lines,
            "deleted_lines": deleted_lines,
            "total_changed_lines": added_lines + deleted_lines,
        },
    }


def scan_text_patterns(text: str, patterns: list[tuple[str, re.Pattern]]) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        for kind, pattern in patterns:
            if pattern.search(line):
                findings.append({"kind": kind, "line": line_number})
    return {"findings": findings, "count": len(findings)}


def classify_review_risk(changed_files: list[str], patch_text: str, diff_stats: dict[str, Any], secret_scan: dict[str, Any], dependency_scan: dict[str, Any]) -> tuple[list[str], list[str], list[str], bool]:
    risk_tags: set[str] = set()
    sensitive_files: list[str] = []
    context_hints: set[str] = set()
    lower_patch = patch_text.lower()
    for path in changed_files:
        lower_path = path.lower()
        if lower_path.startswith("gateway/"):
            risk_tags.add("gateway-critical")
            context_hints.add("expand gateway source and related gateway tests")
        if lower_path == "hermes_cli/agent_run.py" or "agent-runner" in lower_path:
            risk_tags.add("runner-core")
            context_hints.add("expand agent-runner state machine and tests")
        if any(token in lower_path for token in ("systemd", "service", "restart", "lifecycle")):
            risk_tags.add("ops-critical")
            context_hints.add("expand ops/restart lifecycle context")
        if any(token in lower_path for token in (".env", "auth", "token", "keyring", "credential", "secret")):
            risk_tags.add("security-critical")
            sensitive_files.append(path)
            context_hints.add("expand security-sensitive file context")
        if any(token in lower_path for token in ("migration", "schema", "deploy", "rollback")):
            risk_tags.add("release-critical")
            risk_tags.add("requires-human")
            context_hints.add("expand release/deployment and rollback context")
        if any(token in lower_path for token in ("package-lock.json", "pnpm-lock.yaml", "yarn.lock", "poetry.lock", "uv.lock", "pyproject.toml", "requirements.txt")):
            risk_tags.add("dependency-risk")
            context_hints.add("expand dependency and packaging context")
    if any(token in lower_patch for token in ("restart", "systemd", "service", "lifecycle")):
        risk_tags.add("ops-critical")
    if any(token in lower_patch for token in ("deploy", "rollback", "db_migration", "force push", "force-push", "git push", "alter table")):
        risk_tags.add("release-critical")
        risk_tags.add("requires-human")
    if secret_scan.get("findings"):
        risk_tags.add("security-critical")
        context_hints.add("inspect secret scan findings before review")
    if dependency_scan.get("findings"):
        risk_tags.add("dependency-risk")
        context_hints.add("inspect dependency/install-script findings before review")
    if diff_stats.get("files_changed", 0) > 5 or diff_stats.get("total_changed_lines", 0) > 400:
        risk_tags.add("large-change")
        context_hints.add("expand additional changed files due to large diff")
    if changed_files and all(path.startswith("docs/") or path.startswith("tests/") or path.endswith(".md") for path in changed_files):
        risk_tags.add("docs-tests-only")
    deep_tags = {"gateway-critical", "runner-core", "ops-critical", "security-critical", "release-critical", "large-change", "requires-human", "dependency-risk"}
    requires_deep = bool(risk_tags & deep_tags)
    return sorted(risk_tags), sensitive_files, sorted(context_hints), requires_deep


def select_review_tests(changed_files: list[str]) -> list[str]:
    selected: list[str] = []
    def add(command: str) -> None:
        if command not in selected:
            selected.append(command)
    for path in changed_files:
        lower_path = path.lower()
        if lower_path == "hermes_cli/agent_run.py" or "agent-runner" in lower_path:
            add("python -m pytest tests/hermes_cli/test_agent_run.py -o 'addopts=' -q")
        if lower_path.startswith("gateway/"):
            add("python -m pytest tests/gateway/ -o 'addopts=' -q")
        if lower_path == "hermes_cli/commands.py" or "command" in lower_path and lower_path.startswith("gateway/"):
            add("python -m pytest tests/gateway/ -o 'addopts=' -q")
            add("unknown-command regression")
        if lower_path == "pyproject.toml" or lower_path.endswith("pyproject.toml.patch"):
            add("python -m py_compile hermes_cli/agent_run.py")
            add("agent-run CLI smoke")
    if changed_files and all(path.startswith("docs/") or path.endswith(".md") for path in changed_files):
        add("markdown/readback check")
    return selected


@contextmanager
def exclusive_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(
                json.dumps(
                    {
                        "owner_pid": os.getpid(),
                        "locked_at": utc_now(),
                        "lock_path": str(lock_path),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            fh.flush()
            os.fsync(fh.fileno())
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class RunPaths:
    home: Path
    runs_root: Path
    worktrees_root: Path
    locks_root: Path
    project_slug: str
    run_id: str

    @property
    def run_dir(self) -> Path:
        return self.runs_root / self.project_slug / self.run_id

    @property
    def state_path(self) -> Path:
        return self.run_dir / "state.json"

    @property
    def events_path(self) -> Path:
        return self.run_dir / "events.jsonl"

    @property
    def index_path(self) -> Path:
        return self.runs_root / "index.jsonl"

    @property
    def run_lock_path(self) -> Path:
        return self.locks_root / "run" / f"{self.run_id}.lock"

    @property
    def logs_dir(self) -> Path:
        return self.run_dir / "logs"

    @property
    def artifacts_dir(self) -> Path:
        return self.run_dir / "artifacts"

    @property
    def decisions_path(self) -> Path:
        return self.run_dir / "decisions.log"

    @property
    def policy_checks_path(self) -> Path:
        return self.run_dir / "policy_checks.jsonl"

    @property
    def event_dedup_path(self) -> Path:
        return self.run_dir / "event_dedup.jsonl"


class RunStore:
    def __init__(self, home: Path | None = None):
        self.home = home or get_hermes_home()
        self.runs_root = self.home / "agent-runs"
        self.worktrees_root = self.home / "worktrees"
        self.locks_root = self.runs_root / "locks"

    def paths(self, project_slug: str, run_id: str) -> RunPaths:
        return RunPaths(
            home=self.home,
            runs_root=self.runs_root,
            worktrees_root=self.worktrees_root,
            locks_root=self.locks_root,
            project_slug=project_slug,
            run_id=run_id,
        )

    def _event(self, run_id: str, event_type: str, **fields: Any) -> dict[str, Any]:
        return {
            "event_id": uuid.uuid4().hex,
            "run_id": run_id,
            "event_type": event_type,
            "actor": "agent-run",
            "timestamp": utc_now(),
            **fields,
        }

    def _write_state(self, paths: RunPaths, state: dict[str, Any], event: dict[str, Any]) -> None:
        state = dict(state)
        state["updated_at"] = utc_now()
        state["state_version"] = int(state.get("state_version", 0)) + 1
        atomic_write_json(paths.state_path, state)
        append_jsonl(paths.events_path, event | {"state_version": state["state_version"]})
        self._append_index(state)

    def _append_index(self, state: dict[str, Any]) -> None:
        entry = {
            "run_id": state["run_id"],
            "project": state.get("project"),
            "project_slug": state.get("project_slug"),
            "repo": state.get("repo"),
            "stage": state.get("stage"),
            "created_at": state.get("created_at"),
            "updated_at": state.get("updated_at"),
            "summary": state.get("task"),
            "terminal": state.get("stage") in TERMINAL_STAGES,
        }
        append_jsonl(self.runs_root / "index.jsonl", entry)

    def create_run(
        self,
        *,
        project: str,
        repo: str,
        task: str,
        agent: str = "codex",
        base_branch: str = "main",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        project_slug = slugify(project, default="project")
        task_slug = slugify(task, default="task")
        if run_id:
            run_id = slugify(run_id, default="run")
        else:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            run_id = f"{stamp}-{task_slug[:40]}"
        paths = self.paths(project_slug, run_id)
        with exclusive_lock(paths.run_lock_path):
            if paths.state_path.exists():
                raise SystemExit(f"run already exists: {run_id}")
            paths.logs_dir.mkdir(parents=True, exist_ok=True)
            paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
            (paths.run_dir / "brief.md").write_text(task.strip() + "\n", encoding="utf-8")
            worktree = self.worktrees_root / project_slug / run_id / slugify(agent, default="agent")
            state = {
                "run_id": run_id,
                "project": project,
                "project_slug": project_slug,
                "task": task,
                "task_slug": task_slug,
                "repo": str(Path(repo).expanduser().resolve()),
                "agent": slugify(agent, default="agent"),
                "base_branch": slugify(base_branch, default="main"),
                "branch": f"agent/{slugify(agent, default='agent')}/{task_slug}",
                "worktree": str(worktree),
                "run_dir": str(paths.run_dir),
                "logs_dir": str(paths.logs_dir),
                "artifacts_dir": str(paths.artifacts_dir),
                "stage": "BRIEF_READY",
                "previous_stage": None,
                "attempt": 0,
                "state_version": 0,
                "runner_epoch": 0,
                "pid": None,
                "started_at": None,
                "timeout_at": None,
                "runner_lease_owner": None,
                "runner_lease_expires_at": None,
                "last_heartbeat_at": None,
                "pending_decision": None,
                "artifact_attempts": {},
                "current_artifact_attempt": {},
                "risk_policy": "R3/R4 require Jack confirmation; deploy/db/git-push disabled in Phase 1 MVP",
                "execution_enabled": False,
                "policy": {
                    "mode": "phase1_no_execute",
                    "allowed_operations": sorted(PATH_SCOPED_ALLOWED_OPERATIONS),
                    "blocked_operations": sorted(BLOCKED_OPERATIONS),
                    "allowed_path_roots": [str(worktree), str(paths.artifacts_dir), str(paths.logs_dir)],
                    "blocked_paths": DEFAULT_BLOCKED_PATHS,
                    "blocked_networks": DEFAULT_BLOCKED_NETWORKS,
                    "allowed_networks": [],
                },
                "created_at": utc_now(),
                "updated_at": utc_now(),
            }
            event = self._event(run_id, "RUN_CREATED", next_state="BRIEF_READY", reason="phase1_mvp_no_execute")
            self._write_state(paths, state, event)
            return state

    def load_state(self, run_ref: str) -> tuple[RunPaths, dict[str, Any]]:
        matches = list(self._find_states(run_ref))
        if not matches:
            raise SystemExit(f"run not found: {run_ref}")
        if len(matches) > 1:
            ids = ", ".join(state["run_id"] for _, state in matches[:10])
            raise SystemExit(f"run ref is ambiguous: {run_ref} matches {ids}")
        return matches[0]

    def _find_states(self, run_ref: str | None = None) -> Iterable[tuple[RunPaths, dict[str, Any]]]:
        if not self.runs_root.exists():
            return []
        results: list[tuple[RunPaths, dict[str, Any]]] = []
        for state_path in self.runs_root.glob("*/**/state.json"):
            if "/locks/" in str(state_path):
                continue
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            run_id = str(state.get("run_id", ""))
            if run_ref and run_ref not in {run_id, run_id[: len(run_ref)]} and run_ref not in run_id:
                continue
            project_slug = state.get("project_slug") or state_path.parent.parent.name
            results.append((self.paths(project_slug, run_id), state))
        results.sort(key=lambda item: item[1].get("updated_at", ""), reverse=True)
        return results

    def list_runs(self, *, stage: str | None = None, project: str | None = None) -> list[dict[str, Any]]:
        states = [state for _, state in self._find_states(None)]
        if stage:
            states = [s for s in states if str(s.get("stage", "")).lower() == stage.lower()]
        if project:
            project_slug = slugify(project, default="project")
            states = [s for s in states if s.get("project_slug") == project_slug or s.get("project") == project]
        return states

    def transition(self, run_ref: str, action: str, reason: str | None = None) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            current = state.get("stage")
            if current in TERMINAL_STAGES and action != "recover":
                raise SystemExit(f"run is terminal ({current}); refusing {action}")
            next_stage = SAFE_STAGE_TRANSITIONS[action]
            if action == "pause":
                state["paused_from"] = current
            elif action == "continue":
                if current != "PAUSED":
                    raise SystemExit(f"run is not PAUSED (current: {current})")
                next_stage = state.get("paused_from") or "BRIEF_READY"
                state["paused_from"] = None
            state["previous_stage"] = current
            state["stage"] = next_stage
            event = self._event(
                state["run_id"],
                f"RUN_{action.upper()}",
                previous_state=current,
                next_state=next_stage,
                reason=reason or action,
            )
            self._write_state(paths, state, event)
            return state

    def reconcile(self, run_ref: str) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            current = state.get("stage")
            artifacts = self._artifact_summary(paths)
            logs = sorted(p.name for p in paths.logs_dir.glob("*")) if paths.logs_dir.exists() else []
            runner_stale = self._runner_stale(state)
            next_stage = RUNNER_STALE_STAGE if runner_stale and current not in TERMINAL_STAGES else current
            state["last_reconciled_at"] = utc_now()
            if next_stage != current:
                state["previous_stage"] = current
                state["stage"] = next_stage
            state["reconcile_summary"] = {
                "stage_before": current,
                "artifact_complete": artifacts["complete"],
                "artifact_files": artifacts["files"],
                "logs": logs,
                "terminal": current in TERMINAL_STAGES,
                "runner_stale": runner_stale,
                "side_effects": "none; stale reconcile only marks state" if runner_stale else "none; phase1 reconcile is read/metadata only",
            }
            event_type = "RUNNER_STALE" if next_stage != current else "RUN_RECONCILED"
            event = self._event(
                state["run_id"],
                event_type,
                previous_state=current,
                next_state=next_stage,
                reason="runner_stale_timeout_no_execute" if runner_stale else "manual_reconcile_no_side_effects",
            )
            self._write_state(paths, state, event)
            return state

    def _runner_stale(self, state: dict[str, Any]) -> bool:
        if state.get("stage") in TERMINAL_STAGES:
            return False
        now = datetime.now(timezone.utc)
        for field in ("timeout_at", "runner_lease_expires_at"):
            value = state.get(field)
            if not value:
                continue
            try:
                if datetime.fromisoformat(str(value)) <= now:
                    return True
            except ValueError:
                continue
        return False

    def _artifact_summary(self, paths: RunPaths) -> dict[str, Any]:
        if not paths.artifacts_dir.exists():
            return {"complete": False, "files": [], "manifest_exists": False, "manifest_valid": False, "hash_errors": []}
        files = sorted(str(p.relative_to(paths.artifacts_dir)) for p in paths.artifacts_dir.rglob("*") if p.is_file())
        complete = ".COMPLETE" in files or "COMPLETE" in files or any(name.endswith("/.COMPLETE") for name in files)
        manifest_path = paths.artifacts_dir / "manifest.json"
        hash_errors: list[str] = []
        manifest_valid = False
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                entries = manifest.get("files", manifest if isinstance(manifest, list) else [])
                if not isinstance(entries, list):
                    raise ValueError("manifest files must be a list")
                for entry in entries:
                    if not isinstance(entry, dict):
                        hash_errors.append("manifest entry is not an object")
                        continue
                    rel = entry.get("path") or entry.get("name")
                    expected = entry.get("sha256") or entry.get("hash")
                    if not rel or not expected:
                        hash_errors.append(f"manifest entry missing path/sha256: {entry!r}")
                        continue
                    expected = str(expected).removeprefix("sha256:")
                    file_path = (paths.artifacts_dir / str(rel)).resolve()
                    try:
                        file_path.relative_to(paths.artifacts_dir.resolve())
                    except ValueError:
                        hash_errors.append(f"artifact path escapes artifacts dir: {rel}")
                        continue
                    if not file_path.exists() or not file_path.is_file():
                        hash_errors.append(f"artifact missing: {rel}")
                        continue
                    actual = sha256_file(file_path)
                    if actual != expected:
                        hash_errors.append(f"sha256 mismatch for {rel}: expected {expected}, got {actual}")
                manifest_valid = not hash_errors
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                hash_errors.append(f"manifest invalid: {exc}")
        return {
            "complete": complete,
            "files": files[:100],
            "manifest_exists": manifest_path.exists(),
            "manifest_valid": manifest_valid,
            "hash_errors": hash_errors,
        }

    def artifact_status(self, run_ref: str) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        return {
            "run_id": state["run_id"],
            "artifacts_dir": str(paths.artifacts_dir),
            **self._artifact_summary(paths),
        }

    def create_artifact_attempt(self, run_ref: str, *, agent: str | None = None) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            agent_slug = slugify(agent or state.get("agent") or "agent", default="agent")
            attempts = dict(state.get("artifact_attempts") or {})
            attempt = int(attempts.get(agent_slug, 0)) + 1
            attempt_dir = paths.artifacts_dir / agent_slug / f"attempt-{attempt:03d}"
            attempt_dir.mkdir(parents=True, exist_ok=True)
            attempts[agent_slug] = attempt
            current = dict(state.get("current_artifact_attempt") or {})
            current[agent_slug] = str(attempt_dir)
            state["artifact_attempts"] = attempts
            state["current_artifact_attempt"] = current
            result = {
                "run_id": state["run_id"],
                "agent": agent_slug,
                "attempt": attempt,
                "attempt_dir": str(attempt_dir),
                "manifest_path": str(attempt_dir / "manifest.json"),
                "execution_enabled": bool(state.get("execution_enabled", False)),
            }
            event = self._event(
                state["run_id"],
                "ARTIFACT_ATTEMPT_CREATED",
                previous_state=state.get("stage"),
                next_state=state.get("stage"),
                agent=agent_slug,
                attempt=attempt,
                attempt_dir=str(attempt_dir),
                reason="artifact_attempt_no_execute",
            )
            self._write_state(paths, state, event)
            return result

    def heartbeat(
        self,
        run_ref: str,
        *,
        heartbeat_interval: int = 30,
        timeout_seconds: int = 3600,
        lease_owner: str | None = None,
    ) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            current = state.get("stage")
            if current in TERMINAL_STAGES:
                return state
            now = datetime.now(timezone.utc)
            owner = lease_owner or f"{os.uname().nodename}:{os.getpid()}"
            lease_expires_at = state.get("runner_lease_expires_at")
            lease_active = False
            if lease_expires_at:
                try:
                    lease_active = datetime.fromisoformat(lease_expires_at) > now
                except ValueError:
                    lease_active = False
            current_owner = state.get("runner_lease_owner")
            if lease_active and current_owner and current_owner != owner:
                raise SystemExit(f"active runner lease held by {current_owner}; refusing heartbeat from {owner}")
            if not lease_active or current_owner != owner:
                state["runner_epoch"] = int(state.get("runner_epoch", 0)) + 1
            state["pid"] = os.getpid()
            state["started_at"] = state.get("started_at") or now.isoformat(timespec="seconds")
            state["last_heartbeat_at"] = now.isoformat(timespec="seconds")
            state["timeout_at"] = (now + timedelta(seconds=timeout_seconds)).isoformat(timespec="seconds")
            state["runner_lease_owner"] = owner
            lease_seconds = max(heartbeat_interval * 3, 60)
            state["runner_lease_expires_at"] = (now + timedelta(seconds=lease_seconds)).isoformat(timespec="seconds")
            event = self._event(
                state["run_id"],
                "RUN_HEARTBEAT",
                previous_state=current,
                next_state=current,
                runner_epoch=state["runner_epoch"],
                runner_lease_owner=owner,
                reason="supervisor_heartbeat_no_execute",
            )
            self._write_state(paths, state, event)
            return state

    def record_event(
        self,
        run_ref: str,
        event_id: str,
        *,
        stage: str | None = None,
        attempt: int | None = None,
        event_type: str = "EXTERNAL_EVENT",
    ) -> dict[str, Any]:
        if not event_id or not str(event_id).strip():
            raise SystemExit("event_id is required")
        event_id = slugify(str(event_id), default="event")
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            seen = list(state.get("processed_event_ids") or [])
            duplicate = event_id in seen
            result = {
                "run_id": state["run_id"],
                "event_id": event_id,
                "duplicate": duplicate,
                "stage": state.get("stage"),
                "attempt": state.get("attempt"),
                "state_version": state.get("state_version"),
                "recorded_at": utc_now(),
            }
            if duplicate:
                append_jsonl(paths.event_dedup_path, result)
                return result

            if stage:
                state["previous_stage"] = state.get("stage")
                state["stage"] = slugify(stage.upper(), default="STAGE")
            if attempt is not None:
                state["attempt"] = int(attempt)
            seen.append(event_id)
            state["processed_event_ids"] = seen[-200:]
            event = self._event(
                state["run_id"],
                event_type,
                event_id=event_id,
                previous_state=result["stage"],
                next_state=state.get("stage"),
                attempt=state.get("attempt"),
                reason="phase2_event_id_dedup_mvp",
            )
            self._write_state(paths, state, event)
            written_state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            result.update(
                {
                    "stage": written_state.get("stage"),
                    "attempt": written_state.get("attempt"),
                    "state_version": written_state.get("state_version"),
                }
            )
            append_jsonl(paths.event_dedup_path, result)
            return result

    def _load_policy_file(self, policy_file: str | None) -> dict[str, Any]:
        if not policy_file:
            return {}
        policy_path = Path(policy_file).expanduser().resolve()
        values: dict[str, Any] = {"policy_source": str(policy_path)}
        current_key: str | None = None
        for raw_line in policy_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.endswith(":") and not line.startswith("-"):
                current_key = line[:-1].strip()
                values.setdefault(current_key, [])
            elif line.startswith("-") and current_key:
                values.setdefault(current_key, []).append(line[1:].strip().strip('"\''))
        return values

    def policy_check(
        self,
        run_ref: str,
        *,
        operation: str,
        path: str | None = None,
        target: str | None = None,
        policy_file: str | None = None,
    ) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        operation = slugify(operation.lower(), default="operation")
        policy = dict(state.get("policy") or {})
        file_policy = self._load_policy_file(policy_file)
        policy.update({k: v for k, v in file_policy.items() if k != "policy_source"})
        blocked = set(policy.get("blocked_operations") or BLOCKED_OPERATIONS)
        allowed_ops = set(policy.get("allowed_operations") or PATH_SCOPED_ALLOWED_OPERATIONS)
        allowed_roots = [Path(root).expanduser().resolve() for root in policy.get("allowed_path_roots", [])]
        blocked_paths = list(policy.get("blocked_paths") or DEFAULT_BLOCKED_PATHS)
        blocked_networks = set(policy.get("blocked_networks") or DEFAULT_BLOCKED_NETWORKS)
        allowed_networks = set(policy.get("allowed_networks") or [])
        result = {
            "run_id": state["run_id"],
            "operation": operation,
            "path": path,
            "target": target,
            "decision": "block",
            "reason": "operation is not allowed in no-execute policy",
            "requires_human": True,
            "execution_enabled": bool(state.get("execution_enabled", False)),
            "policy_source": file_policy.get("policy_source", "state"),
            "checked_at": utc_now(),
        }
        if operation == "network":
            if target in blocked_networks:
                result["reason"] = f"network target blocked by policy: {target}"
            elif target in allowed_networks:
                result.update({"decision": "allow", "reason": "network target is explicitly allowed", "requires_human": False})
            else:
                result["reason"] = "network target is not explicitly allowed"
        elif operation in blocked:
            result["reason"] = f"operation blocked by policy: {operation}"
        elif operation in allowed_ops:
            if not path:
                result["reason"] = "path is required for path-scoped operation"
            else:
                target_path = Path(path).expanduser().resolve()
                if any(part in str(target_path) for part in blocked_paths):
                    result["reason"] = "path matches blocked secret/browser/credential pattern"
                else:
                    for root in allowed_roots:
                        try:
                            target_path.relative_to(root)
                        except ValueError:
                            continue
                        result.update({"decision": "allow", "reason": "path is inside allowed workspace", "requires_human": False})
                        break
                    else:
                        result["reason"] = "path is outside allowed workspace"
        append_jsonl(paths.policy_checks_path, result)
        if file_policy:
            with exclusive_lock(paths.run_lock_path):
                state = json.loads(paths.state_path.read_text(encoding="utf-8"))
                state["phase3_policy"] = policy
                event = self._event(state["run_id"], "POLICY_LOADED", previous_state=state.get("stage"), next_state=state.get("stage"), reason="phase3_policy_as_code_no_execute")
                self._write_state(paths, state, event)
        return result

    def security_scan(self, run_ref: str, *, file_path: str, kind: str = "artifact") -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        target = Path(file_path).expanduser().resolve()
        text = target.read_text(encoding="utf-8", errors="replace")
        secret_findings = sorted({name for name, pattern in SECRET_PATTERNS if pattern.search(text)})
        dependency_findings = sorted({name for name, pattern in DEPENDENCY_PATTERNS if pattern.search(text)})
        result = {
            "run_id": state["run_id"],
            "kind": slugify(kind, default="artifact"),
            "file": str(target),
            "decision": "block" if secret_findings or dependency_findings else "allow",
            "secret_findings": secret_findings,
            "dependency_findings": dependency_findings,
            "execution_enabled": bool(state.get("execution_enabled", False)),
            "checked_at": utc_now(),
        }
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            scans = list(state.get("security_scans") or [])
            scans.append(result)
            state["security_scans"] = scans[-50:]
            event = self._event(state["run_id"], "SECURITY_SCANNED", previous_state=state.get("stage"), next_state=state.get("stage"), decision=result["decision"], reason="phase3_secret_dependency_scan_no_execute")
            self._write_state(paths, state, event)
        append_jsonl(paths.run_dir / "security_scans.jsonl", result)
        return result

    def webhook_check(
        self,
        run_ref: str,
        *,
        payload: str,
        timestamp: str,
        nonce: str,
        signature: str,
        secret: str,
        max_skew_seconds: int = 300,
    ) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            seen = list(state.get("webhook_nonces") or [])
            now = int(time.time())
            try:
                ts = int(timestamp)
            except ValueError:
                ts = 0
            expected = hmac.new(secret.encode(), f"{timestamp}.{nonce}.{payload}".encode(), hashlib.sha256).hexdigest()
            replay = nonce in seen
            valid = bool(secret) and hmac.compare_digest(expected, signature) and abs(now - ts) <= max_skew_seconds and not replay
            result = {
                "run_id": state["run_id"],
                "decision": "allow" if valid else "block",
                "signature_valid": hmac.compare_digest(expected, signature),
                "timestamp_valid": abs(now - ts) <= max_skew_seconds,
                "replay": replay,
                "nonce": nonce,
                "execution_enabled": bool(state.get("execution_enabled", False)),
                "checked_at": utc_now(),
            }
            if valid:
                seen.append(nonce)
                state["webhook_nonces"] = seen[-200:]
            event = self._event(
                state["run_id"],
                "WEBHOOK_CHECKED",
                previous_state=state.get("stage"),
                next_state=state.get("stage"),
                decision=result["decision"],
                replay=replay,
                reason="phase2_webhook_hmac_nonce_no_execute",
            )
            self._write_state(paths, state, event)
            append_jsonl(paths.run_dir / "webhook_checks.jsonl", result)
            return result

    def reconcile_all(self, *, project: str | None = None) -> dict[str, Any]:
        candidates = [s for s in self.list_runs(project=project) if s.get("stage") not in TERMINAL_STAGES]
        results = []
        for state in candidates:
            results.append(self.reconcile(state["run_id"]))
        return {"count": len(results), "runs": [s["run_id"] for s in results], "side_effects": "none; scanned and reconciled state only"}

    def bind_review(self, run_ref: str, *, agent: str, attempt: int, patch_path: str, brief_path: str) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            agent_slug = slugify(agent, default="reviewer")
            patch_file = Path(patch_path).expanduser().resolve()
            brief_file = Path(brief_path).expanduser().resolve()
            result = {
                "run_id": state["run_id"],
                "agent": agent_slug,
                "attempt": int(attempt),
                "patch_sha256": sha256_file(patch_file),
                "brief_sha256": sha256_file(brief_file),
                "patch": str(patch_file),
                "brief": str(brief_file),
                "execution_enabled": bool(state.get("execution_enabled", False)),
                "bound_at": utc_now(),
            }
            bindings = list(state.get("review_bindings") or [])
            bindings.append(result)
            state["review_bindings"] = bindings
            event = self._event(state["run_id"], "REVIEW_BOUND", previous_state=state.get("stage"), next_state=state.get("stage"), agent=agent_slug, attempt=int(attempt), reason="phase2_review_binding_no_execute")
            self._write_state(paths, state, event)
            return result

    def plan_notification(self, run_ref: str, *, channel: str, event: str, message: str) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            fingerprint = hashlib.sha256(f"{channel}\0{event}\0{message}".encode()).hexdigest()
            plans = dict(state.get("notification_plan") or {})
            previous = plans.get(fingerprint) or {}
            count = int(previous.get("count", 0)) + 1
            backoff = min(60 * (2 ** (count - 1)), 3600)
            result = {
                "run_id": state["run_id"],
                "channel": slugify(channel, default="channel"),
                "event": slugify(event, default="event"),
                "fingerprint": fingerprint,
                "count": count,
                "backoff_seconds": backoff,
                "should_send": count == 1,
                "execution_enabled": bool(state.get("execution_enabled", False)),
                "planned_at": utc_now(),
            }
            plans[fingerprint] = result
            state["notification_plan"] = plans
            event_obj = self._event(state["run_id"], "NOTIFICATION_PLANNED", previous_state=state.get("stage"), next_state=state.get("stage"), fingerprint=fingerprint, should_send=result["should_send"], reason="phase2_notification_backoff_no_execute")
            self._write_state(paths, state, event_obj)
            return result

    def budget_check(
        self,
        run_ref: str,
        *,
        revisions: int,
        agent_calls: int,
        diff_lines: int,
        max_revisions: int,
        max_agent_calls: int,
        max_diff_lines: int,
    ) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            usage = {"revisions": revisions, "agent_calls": agent_calls, "diff_lines": diff_lines}
            limits = {"max_revisions": max_revisions, "max_agent_calls": max_agent_calls, "max_diff_lines": max_diff_lines}
            violations = [name for name, used, limit in (("revisions", revisions, max_revisions), ("agent_calls", agent_calls, max_agent_calls), ("diff_lines", diff_lines, max_diff_lines)) if used > limit]
            result = {
                "run_id": state["run_id"],
                "decision": "block" if violations else "allow",
                "usage": usage,
                "limits": limits,
                "violations": violations,
                "execution_enabled": bool(state.get("execution_enabled", False)),
                "checked_at": utc_now(),
            }
            state["budget"] = result
            event = self._event(state["run_id"], "BUDGET_CHECKED", previous_state=state.get("stage"), next_state=state.get("stage"), decision=result["decision"], reason="phase2_budget_no_execute")
            self._write_state(paths, state, event)
            return result

    def verify_gate(self, run_ref: str, *, result: str, summary: str = "") -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            current = state.get("stage")
            status = slugify(result.lower(), default="unknown")
            gate = {"result": status, "summary": summary, "checked_at": utc_now(), "execution_enabled": False}
            state["verification_gate"] = gate
            state["previous_stage"] = current
            state["stage"] = "HERMES_VERIFYING" if status == "pass" else "REVISION_REQUIRED"
            event = self._event(state["run_id"], "VERIFY_GATE_RECORDED", previous_state=current, next_state=state["stage"], result=status, reason="phase4_verify_gate_no_execute")
            self._write_state(paths, state, event)
            return {"run_id": state["run_id"], "stage": state["stage"], **gate}

    def review_gate(self, run_ref: str, *, decision: str, summary: str = "") -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            current = state.get("stage")
            verdict = slugify(decision.lower(), default="unknown")
            next_stage = "READY_TO_MERGE" if verdict in {"approve", "pass", "approved"} else "REVISION_REQUIRED"
            gate = {"decision": verdict, "summary": summary, "reviewed_at": utc_now(), "execution_enabled": False}
            state["review_gate"] = gate
            state["previous_stage"] = current
            state["stage"] = next_stage
            event = self._event(state["run_id"], "REVIEW_GATE_RECORDED", previous_state=current, next_state=next_stage, decision=verdict, reason="phase4_review_gate_no_execute")
            self._write_state(paths, state, event)
            return {"run_id": state["run_id"], "stage": next_stage, **gate}

    def bind_deployment_plan(
        self,
        run_ref: str,
        *,
        service: str,
        environment: str,
        plan_path: str,
        previous_version: str,
        rollback_command: str,
        smoke_command: str,
    ) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            deploy_id = f"deploy-{uuid.uuid4().hex[:12]}"
            plan_file = Path(plan_path).expanduser().resolve()
            result = {
                "run_id": state["run_id"],
                "deploy_id": deploy_id,
                "service": slugify(service, default="service"),
                "environment": slugify(environment, default="env"),
                "plan": str(plan_file),
                "plan_sha256": sha256_file(plan_file),
                "previous_version": previous_version,
                "rollback_command": rollback_command,
                "smoke_command": smoke_command,
                "execution_enabled": False,
                "bound_at": utc_now(),
            }
            state["deployment_plan"] = result
            event = self._event(state["run_id"], "DEPLOYMENT_PLAN_BOUND", previous_state=state.get("stage"), next_state=state.get("stage"), deploy_id=deploy_id, reason="phase4_deployment_plan_no_execute")
            self._write_state(paths, state, event)
        append_jsonl(paths.run_dir / "deployments.jsonl", result)
        return result

    def create_deploy_lock(self, run_ref: str, *, service: str) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        service_slug = slugify(service, default="service")
        lock_path = paths.run_dir / "deploy" / f"{service_slug}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        result = {"run_id": state["run_id"], "service": service_slug, "lock_path": str(lock_path), "locked": True, "execution_enabled": False, "locked_at": utc_now()}
        atomic_write_json(lock_path, result)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            state["deploy_lock"] = result
            event = self._event(state["run_id"], "DEPLOY_LOCK_CREATED", previous_state=state.get("stage"), next_state=state.get("stage"), service=service_slug, reason="phase4_deploy_lock_no_execute")
            self._write_state(paths, state, event)
        append_jsonl(paths.run_dir / "deployments.jsonl", result)
        return result

    def request_deploy_decision(self, run_ref: str, *, operation: str, risk: str, reason: str) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            op = slugify(operation, default="deploy")
            risk_level = risk.upper()
            pending = {
                "decision_id": f"decision-{uuid.uuid4().hex[:12]}",
                "operation": op,
                "risk": risk_level,
                "reason": reason,
                "requires_human": True,
                "confirmation_code": uuid.uuid4().hex[:6].upper() if risk_level == "R4" else None,
                "execution_enabled": False,
                "requested_at": utc_now(),
            }
            state["pending_decision"] = pending
            event = self._event(state["run_id"], "DEPLOY_DECISION_REQUESTED", previous_state=state.get("stage"), next_state=state.get("stage"), operation=op, risk=risk_level, reason="phase4_human_gate_no_execute")
            self._write_state(paths, state, event)
        append_jsonl(paths.decisions_path, pending)
        return {"run_id": state["run_id"], **pending}

    def record_smoke_result(self, run_ref: str, *, result: str, summary: str = "") -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            payload = {"run_id": state["run_id"], "result": slugify(result.lower(), default="unknown"), "summary": summary, "execution_enabled": False, "recorded_at": utc_now()}
            state["smoke_result"] = payload
            event = self._event(state["run_id"], "SMOKE_RESULT_RECORDED", previous_state=state.get("stage"), next_state=state.get("stage"), result=payload["result"], reason="phase4_smoke_result_no_execute")
            self._write_state(paths, state, event)
        append_jsonl(paths.run_dir / "deployments.jsonl", payload)
        return payload

    def record_monitor_window(self, run_ref: str, *, minutes: int, summary: str = "") -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            payload = {"run_id": state["run_id"], "monitor_minutes": int(minutes), "summary": summary, "retain_artifacts": True, "retain_worktree": True, "execution_enabled": False, "recorded_at": utc_now()}
            state["monitor_window"] = payload
            event = self._event(state["run_id"], "MONITOR_WINDOW_RECORDED", previous_state=state.get("stage"), next_state=state.get("stage"), monitor_minutes=int(minutes), reason="phase4_monitor_window_no_execute")
            self._write_state(paths, state, event)
        append_jsonl(paths.run_dir / "deployments.jsonl", payload)
        return payload

    def record_agent_plan(
        self,
        run_ref: str,
        *,
        agent: str,
        command: str,
        args: list[str] | None = None,
        env: list[str] | None = None,
    ) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        agent_slug = slugify(agent, default="agent")
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            current_attempts = dict(state.get("current_artifact_attempt") or {})
            attempt_dir = current_attempts.get(agent_slug)
            if not attempt_dir:
                attempts = dict(state.get("artifact_attempts") or {})
                attempt = int(attempts.get(agent_slug, 0)) + 1
                attempt_path = paths.artifacts_dir / agent_slug / f"attempt-{attempt:03d}"
                attempt_path.mkdir(parents=True, exist_ok=True)
                attempts[agent_slug] = attempt
                current_attempts[agent_slug] = str(attempt_path)
                state["artifact_attempts"] = attempts
                state["current_artifact_attempt"] = current_attempts
                attempt_dir = str(attempt_path)
            worktree = self.worktrees_root / state["project_slug"] / state["run_id"] / agent_slug
            argv = [command, *(args or [])]
            result = {
                "run_id": state["run_id"],
                "agent": agent_slug,
                "argv": argv,
                "cwd": str(worktree),
                "worktree": str(worktree),
                "artifact_attempt_dir": attempt_dir,
                "log_path": str(paths.logs_dir / f"{agent_slug}.log"),
                "allowed_env": [slugify(name, default="ENV").upper() for name in (env or [])],
                "execution_enabled": False,
                "planned_at": utc_now(),
            }
            result["plan_sha256"] = agent_plan_sha256(result)
            state["agent_execution_plan"] = result
            state["execution_preflight"] = None
            state["execution_approval"] = None
            state["execution_intent"] = None
            event = self._event(state["run_id"], "AGENT_PLAN_RECORDED", previous_state=state.get("stage"), next_state=state.get("stage"), agent=agent_slug, reason="phase5_agent_plan_no_execute")
            self._write_state(paths, state, event)
        append_jsonl(paths.run_dir / "execution_plans.jsonl", result)
        return result

    def execution_preflight(self, run_ref: str) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            plan = state.get("agent_execution_plan") or {}
            violations: list[str] = []
            plan_hash = plan.get("plan_sha256")
            if not plan:
                violations.append("missing_agent_execution_plan")
            elif not plan_hash:
                violations.append("missing_plan_sha256")
            elif agent_plan_sha256(plan) != plan_hash:
                violations.append("plan_digest_mismatch")
            if not plan.get("argv"):
                violations.append("missing_argv")
            if not Path(state.get("repo", "/nonexistent")).exists():
                violations.append("repo_missing")
            attempt_dir = plan.get("artifact_attempt_dir")
            if not attempt_dir or not Path(attempt_dir).exists():
                violations.append("artifact_attempt_missing")
            if state.get("pending_decision"):
                violations.append("pending_human_decision")
            if (state.get("budget") or {}).get("decision") == "block":
                violations.append("budget_blocked")
            if any(scan.get("decision") == "block" for scan in state.get("security_scans") or []):
                violations.append("security_scan_blocked")
            result = {
                "run_id": state["run_id"],
                "decision": "block" if violations else "allow",
                "violations": violations,
                "plan_sha256": plan_hash,
                "execution_enabled": False,
                "checked_at": utc_now(),
            }
            state["execution_preflight"] = result
            event = self._event(state["run_id"], "EXECUTION_PREFLIGHT_RECORDED", previous_state=state.get("stage"), next_state=state.get("stage"), decision=result["decision"], reason="phase5_preflight_no_execute")
            self._write_state(paths, state, event)
        append_jsonl(paths.run_dir / "execution_preflights.jsonl", result)
        return result

    def request_execution_intent(self, run_ref: str, *, agent: str, risk: str, reason: str = "") -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            plan = state.get("agent_execution_plan") or {}
            approval_token = uuid.uuid4().hex[:8].upper()
            intent = {
                "intent_id": f"exec-{uuid.uuid4().hex[:12]}",
                "agent": slugify(agent, default="agent"),
                "risk": risk.upper(),
                "reason": reason,
                "requires_approval": True,
                "approval_token": approval_token,
                "approval_token_sha256": hashlib.sha256(approval_token.encode()).hexdigest(),
                "plan_sha256": plan.get("plan_sha256"),
                "execution_enabled": False,
                "requested_at": utc_now(),
            }
            state["execution_intent"] = intent
            state["execution_approval"] = {"approved": False, "intent_id": intent["intent_id"], "plan_sha256": intent.get("plan_sha256"), "execution_enabled": False}
            event = self._event(state["run_id"], "EXECUTION_INTENT_REQUESTED", previous_state=state.get("stage"), next_state=state.get("stage"), agent=intent["agent"], risk=intent["risk"], reason="phase5_execution_intent_no_execute")
            self._write_state(paths, state, event)
        audit_intent = {k: v for k, v in intent.items() if k != "approval_token"}
        append_jsonl(paths.decisions_path, audit_intent)
        return {"run_id": state["run_id"], **intent}

    def approve_execution(self, run_ref: str, *, intent_id: str, token: str) -> dict[str, Any]:
        paths, state = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            intent = state.get("execution_intent") or {}
            if intent.get("intent_id") != intent_id or intent.get("approval_token") != token:
                raise SystemExit("execution approval token mismatch")
            approval = {"intent_id": intent_id, "approved": True, "plan_sha256": intent.get("plan_sha256"), "execution_enabled": False, "approved_at": utc_now()}
            state["execution_approval"] = approval
            event = self._event(state["run_id"], "EXECUTION_APPROVED", previous_state=state.get("stage"), next_state=state.get("stage"), reason="phase5_approval_recorded_no_execute")
            self._write_state(paths, state, event)
        append_jsonl(paths.decisions_path, approval)
        return {"run_id": state["run_id"], **approval}

    def _execution_command_from_state(self, state: dict[str, Any]) -> dict[str, Any]:
        plan = state.get("agent_execution_plan") or {}
        approval = state.get("execution_approval") or {}
        preflight = state.get("execution_preflight") or {}
        plan_hash = plan.get("plan_sha256")
        computed_plan_hash = agent_plan_sha256(plan) if plan else None
        if not plan:
            ready = False
            reason = "missing_agent_execution_plan"
        elif not plan_hash:
            ready = False
            reason = "missing_plan_sha256"
        elif computed_plan_hash != plan_hash:
            ready = False
            reason = "plan_digest_mismatch"
        elif preflight.get("decision") != "allow":
            ready = False
            reason = "preflight_not_allow"
        elif not approval.get("approved"):
            ready = False
            reason = "approval_missing"
        elif preflight.get("plan_sha256") != plan_hash or approval.get("plan_sha256") != plan_hash:
            ready = False
            reason = "plan_changed_after_preflight_or_approval"
        else:
            ready = True
            reason = "ready"
        return {
            "run_id": state["run_id"],
            "agent": plan.get("agent"),
            "argv": plan.get("argv") or [],
            "cwd": plan.get("cwd"),
            "worktree": plan.get("worktree"),
            "artifact_attempt_dir": plan.get("artifact_attempt_dir"),
            "log_path": plan.get("log_path"),
            "allowed_env": plan.get("allowed_env") or [],
            "plan_sha256": plan_hash,
            "ready_after_approval": ready,
            "readiness_reason": reason,
            "execution_enabled": False,
        }

    def execution_command(self, run_ref: str) -> dict[str, Any]:
        _, state = self.load_state(run_ref)
        return self._execution_command_from_state(state)

    def execute_agent(self, run_ref: str, *, confirm_plan_sha256: str, lease_owner: str | None = None) -> dict[str, Any]:
        paths, _ = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            readiness = self._execution_command_from_state(state)
            if not readiness.get("ready_after_approval"):
                raise SystemExit(f"agent execution is not ready: {readiness.get('readiness_reason')}")
            plan = state.get("agent_execution_plan") or {}
            plan_hash = agent_plan_sha256(plan)
            if plan_hash != plan.get("plan_sha256"):
                raise SystemExit("agent execution plan digest mismatch")
            if not hmac.compare_digest(confirm_plan_sha256, plan_hash):
                raise SystemExit("confirmed plan sha256 does not match current plan")
            agent = str(plan.get("agent") or "")
            argv = [str(item) for item in (plan.get("argv") or [])]
            if agent not in {"codex", "claude"}:
                raise SystemExit("unsupported agent for execution")
            if not argv or argv[0] != agent:
                raise SystemExit("agent command must exactly match agent")
            if state.get("agent_process"):
                raise SystemExit("agent process already recorded for this run")
            trusted_executables = state.get("trusted_agent_executables") or {}
            resolved_executable = trusted_executables.get(agent)
            if not resolved_executable:
                raise SystemExit(f"trusted agent executable is not configured: {agent}")
            resolved_executable_path = Path(str(resolved_executable)).resolve()
            if not resolved_executable_path.is_file():
                raise SystemExit(f"trusted agent executable missing: {resolved_executable_path}")
            cwd = Path(str(plan.get("cwd") or "")).resolve()
            worktree = Path(str(plan.get("worktree") or "")).resolve()
            artifact_attempt_dir = Path(str(plan.get("artifact_attempt_dir") or "")).resolve()
            log_path = Path(str(plan.get("log_path") or "")).resolve()
            expected_worktree_root = (self.worktrees_root / state["project_slug"] / state["run_id"] / agent).resolve()
            expected_artifact_root = (paths.artifacts_dir / agent).resolve()
            expected_logs_root = paths.logs_dir.resolve()
            if cwd != worktree:
                raise SystemExit("cwd must equal worktree")
            if not is_relative_to_path(worktree, expected_worktree_root):
                raise SystemExit("worktree must be under expected run agent worktree root")
            if not is_relative_to_path(artifact_attempt_dir, expected_artifact_root):
                raise SystemExit("artifact_attempt_dir must be under expected run agent artifacts directory")
            if not is_relative_to_path(log_path, expected_logs_root):
                raise SystemExit("log_path must be under expected run logs directory")
            for label, path in (("cwd", cwd), ("worktree", worktree), ("artifact_attempt_dir", artifact_attempt_dir)):
                if not path.exists():
                    raise SystemExit(f"{label} missing: {path}")
            if not log_path.parent.exists():
                raise SystemExit(f"log_path parent missing: {log_path.parent}")
            allowed_env = [str(name) for name in (plan.get("allowed_env") or [])]
            child_env = {name: os.environ[name] for name in allowed_env if name in os.environ}
            started_at = utc_now()
            process_binding = uuid.uuid4().hex
            with log_path.open("a", encoding="utf-8") as log_fh:
                launch_argv = [str(resolved_executable_path), *argv[1:]]
                process = subprocess.Popen(launch_argv, cwd=str(cwd), env=child_env, stdout=log_fh, stderr=log_fh)
            stage = "CODEX_RUNNING" if agent == "codex" else "CLAUDE_RUNNING"
            record = {
                "agent": agent,
                "pid": process.pid,
                "process_binding": process_binding,
                "argv": argv,
                "cwd": str(cwd),
                "log_path": str(log_path),
                "artifact_attempt_dir": str(artifact_attempt_dir),
                "plan_sha256": plan_hash,
                "started_at": started_at,
                "lease_owner": lease_owner,
                "execution_enabled": True,
            }
            previous_stage = state.get("stage")
            state["previous_stage"] = previous_stage
            state["stage"] = stage
            state["agent_process"] = record
            event = self._event(state["run_id"], "AGENT_PROCESS_STARTED", previous_state=previous_stage, next_state=stage, agent=agent, pid=process.pid, plan_sha256=plan_hash, reason="phase6_controlled_agent_launch")
            self._write_state(paths, state, event)
        append_jsonl(paths.run_dir / "agent_processes.jsonl", {"run_id": state["run_id"], **record})
        return {
            "run_id": state["run_id"],
            "agent": agent,
            "pid": process.pid,
            "process_binding": process_binding,
            "stage": stage,
            "plan_sha256": plan_hash,
            "log_path": str(log_path),
            "execution_enabled": True,
        }

    def finish_agent(
        self,
        run_ref: str,
        *,
        pid: int,
        process_binding: str,
        exit_code: int,
        result_json: str,
        patch: str,
        test_log: str,
    ) -> dict[str, Any]:
        paths, _ = self.load_state(run_ref)
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            process = state.get("agent_process") or {}
            if not process:
                raise SystemExit("agent process is not recorded for this run")
            agent = str(process.get("agent") or "")
            if agent not in {"codex", "claude"}:
                raise SystemExit("agent process has unsupported agent")
            if int(process.get("pid", -1)) != pid:
                raise SystemExit("agent process pid mismatch")
            recorded_binding = str(process.get("process_binding") or "")
            if not recorded_binding or not hmac.compare_digest(str(process_binding), recorded_binding):
                raise SystemExit("agent process binding mismatch")
            expected_stage = "CODEX_RUNNING" if agent == "codex" else "CLAUDE_RUNNING"
            if state.get("stage") != expected_stage:
                raise SystemExit("run stage does not match recorded agent process")
            plan = state.get("agent_execution_plan") or {}
            plan_hash = plan.get("plan_sha256")
            process_plan_hash = process.get("plan_sha256")
            if not plan or not plan_hash or not process_plan_hash:
                raise SystemExit("agent execution plan is missing")
            computed_plan_hash = agent_plan_sha256(plan)
            if not hmac.compare_digest(str(computed_plan_hash), str(process_plan_hash)) or not hmac.compare_digest(str(plan_hash), str(process_plan_hash)):
                raise SystemExit("agent execution plan digest mismatch")

            attempt_dir = Path(str(process.get("artifact_attempt_dir") or "")).resolve()
            expected_artifact_root = (paths.artifacts_dir / agent).resolve()
            if not is_relative_to_path(attempt_dir, expected_artifact_root):
                raise SystemExit("agent artifact attempt directory must be under current run agent artifacts directory")
            if not attempt_dir.is_dir():
                raise SystemExit("agent artifact attempt directory is missing")
            artifact_inputs = {
                "result_json": result_json,
                "patch": patch,
                "test_log": test_log,
            }
            artifact_paths: dict[str, Path] = {}
            artifact_hashes: dict[str, str] = {}
            artifact_bytes: dict[str, bytes] = {}
            for label, raw_path in artifact_inputs.items():
                raw_artifact_path = Path(raw_path)
                resolved_path = raw_artifact_path.resolve()
                if not is_relative_to_path(resolved_path, attempt_dir):
                    raise SystemExit(f"{label} must be under agent artifact attempt directory")
                artifact_paths[label] = resolved_path
                file_bytes = read_regular_file_no_symlink(raw_artifact_path, resolved_path, label=label)
                artifact_bytes[label] = file_bytes
                artifact_hashes[label] = hashlib.sha256(file_bytes).hexdigest()

            try:
                result_data = json.loads(artifact_bytes["result_json"].decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise SystemExit(f"result_json is not valid UTF-8: {exc}") from exc
            except json.JSONDecodeError as exc:
                raise SystemExit(f"result_json is malformed JSON: {exc}") from exc
            if not isinstance(result_data, dict):
                raise SystemExit("result_json must contain a JSON object")
            required_result_fields = {"status", "summary", "changed_files", "commands_run", "verification"}
            missing_fields = sorted(required_result_fields - set(result_data))
            if missing_fields:
                raise SystemExit(f"result_json missing required fields: {', '.join(missing_fields)}")
            result_status = result_data.get("status")
            if result_status not in {"success", "failure", "blocked"}:
                raise SystemExit("result_json status must be one of: success, failure, blocked")
            if not isinstance(result_data.get("summary"), str) or not result_data["summary"].strip():
                raise SystemExit("result_json summary must be a non-empty string")
            changed_files = result_data.get("changed_files")
            if not isinstance(changed_files, list):
                raise SystemExit("result_json changed_files must be a list")
            for changed_file in changed_files:
                if not isinstance(changed_file, str):
                    raise SystemExit("result_json changed_files entries must be strings")
                changed_path = Path(changed_file)
                if changed_path.is_absolute() or ".." in changed_path.parts or "\x00" in changed_file:
                    raise SystemExit("result_json changed_files entries must be relative paths without '..' or NUL")
            if not isinstance(result_data.get("commands_run"), list):
                raise SystemExit("result_json commands_run must be a list")
            if not isinstance(result_data.get("verification"), dict):
                raise SystemExit("result_json verification must be a dict")

            previous_stage = state.get("stage")
            next_stage = ("CODEX_DONE" if agent == "codex" else "CLAUDE_DONE") if exit_code == 0 and result_status == "success" else "REVISION_REQUIRED"
            completed_at = utc_now()
            record = {
                "agent": agent,
                "pid": pid,
                "process_binding": recorded_binding,
                "exit_code": exit_code,
                "status": result_status,
                "result_json": str(artifact_paths["result_json"]),
                "result_json_sha256": artifact_hashes["result_json"],
                "patch": str(artifact_paths["patch"]),
                "patch_sha256": artifact_hashes["patch"],
                "test_log": str(artifact_paths["test_log"]),
                "test_log_sha256": artifact_hashes["test_log"],
                "completed_at": completed_at,
                "plan_sha256": process_plan_hash,
                "execution_enabled": False,
            }
            state["stage"] = next_stage
            state["agent_result"] = record
            state["agent_process"] = {**process, "completed_at": completed_at, "exit_code": exit_code, "status": "completed"}
            event = self._event(
                state["run_id"],
                "AGENT_PROCESS_COMPLETED",
                previous_state=previous_stage,
                next_state=next_stage,
                agent=agent,
                pid=pid,
                process_binding=recorded_binding,
                exit_code=exit_code,
                status=result_status,
                plan_sha256=process_plan_hash,
                result_json_sha256=artifact_hashes["result_json"],
                patch_sha256=artifact_hashes["patch"],
                test_log_sha256=artifact_hashes["test_log"],
                reason="phase7_agent_finish_artifact_binding",
            )
            self._write_state(paths, state, event)
            append_jsonl(paths.run_dir / "agent_results.jsonl", {"run_id": state["run_id"], **record})
        return {
            "run_id": state["run_id"],
            "agent": agent,
            "pid": pid,
            "process_binding": recorded_binding,
            "exit_code": exit_code,
            "stage": next_stage,
            "result_json_sha256": artifact_hashes["result_json"],
            "patch_sha256": artifact_hashes["patch"],
            "test_log_sha256": artifact_hashes["test_log"],
            "execution_enabled": False,
        }

    def bind_verification(
        self,
        run_ref: str,
        *,
        result: str,
        summary: str,
        verification_json: str,
        log: str,
    ) -> dict[str, Any]:
        allowed_results = {"pass", "fail", "blocked"}
        controller_summary = summary.strip()
        if result not in allowed_results:
            raise SystemExit("verification result must be one of: pass, fail, blocked")
        if not controller_summary:
            raise SystemExit("verification summary must be a non-empty string")

        paths, _ = self.load_state(run_ref)
        run_dir = paths.run_dir.resolve()
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            previous_stage = state.get("stage")
            if "hermes_verification" in state:
                raise SystemExit("hermes_verification already exists for this run")
            if previous_stage not in {"CODEX_DONE", "CLAUDE_DONE"}:
                raise SystemExit("run stage must be CODEX_DONE or CLAUDE_DONE for verification binding")
            agent_result = state.get("agent_result")
            if not isinstance(agent_result, dict):
                raise SystemExit("agent_result is required before verification binding")

            phase7_artifacts = {
                "result_json": "result_json_sha256",
                "patch": "patch_sha256",
                "test_log": "test_log_sha256",
            }
            phase7_hashes: dict[str, str] = {}
            for artifact_field, hash_field in phase7_artifacts.items():
                artifact_value = agent_result.get(artifact_field)
                expected_hash = agent_result.get(hash_field)
                if not isinstance(artifact_value, str) or not isinstance(expected_hash, str) or not expected_hash:
                    raise SystemExit(f"agent_result {artifact_field} and {hash_field} are required")
                artifact_path = Path(artifact_value)
                resolved_artifact_path = artifact_path.resolve()
                if not is_relative_to_path(resolved_artifact_path, run_dir):
                    raise SystemExit(f"agent_result {artifact_field} must be under run directory")
                artifact_bytes = read_regular_file_no_symlink(artifact_path, resolved_artifact_path, label=f"agent_result {artifact_field}")
                actual_hash = hashlib.sha256(artifact_bytes).hexdigest()
                if not hmac.compare_digest(actual_hash, expected_hash):
                    raise SystemExit(f"agent_result {artifact_field} hash mismatch")
                phase7_hashes[hash_field] = expected_hash

            verification_inputs = {
                "verification_json": verification_json,
                "log": log,
            }
            verification_paths: dict[str, Path] = {}
            verification_hashes: dict[str, str] = {}
            verification_bytes: dict[str, bytes] = {}
            for label, raw_path in verification_inputs.items():
                artifact_path = Path(raw_path)
                resolved_artifact_path = artifact_path.resolve()
                if not is_relative_to_path(resolved_artifact_path, run_dir):
                    raise SystemExit(f"{label} must be under run directory")
                artifact_bytes = read_regular_file_no_symlink(artifact_path, resolved_artifact_path, label=label)
                verification_paths[label] = resolved_artifact_path
                verification_bytes[label] = artifact_bytes
                verification_hashes[label] = hashlib.sha256(artifact_bytes).hexdigest()

            try:
                verification_data = json.loads(verification_bytes["verification_json"].decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise SystemExit(f"verification_json is not valid UTF-8: {exc}") from exc
            except json.JSONDecodeError as exc:
                raise SystemExit(f"verification_json is malformed JSON: {exc}") from exc
            if not isinstance(verification_data, dict):
                raise SystemExit("verification_json must contain a JSON object")
            json_status = verification_data.get("status")
            if json_status not in allowed_results:
                raise SystemExit("verification_json status must be one of: pass, fail, blocked")
            json_summary = verification_data.get("summary")
            if not isinstance(json_summary, str) or not json_summary.strip():
                raise SystemExit("verification_json summary must be a non-empty string")
            verification_json_summary = json_summary.strip()
            if not isinstance(verification_data.get("commands_run"), list):
                raise SystemExit("verification_json commands_run must be a list")
            smoke = verification_data.get("smoke")
            if not isinstance(smoke, (dict, bool)):
                raise SystemExit("verification_json smoke must be an object or boolean")
            if json_status != result:
                raise SystemExit("verification result does not match verification_json status")
            if verification_json_summary != controller_summary:
                raise SystemExit("verification summary does not match verification_json summary")
            if verification_data.get("run_id") != state.get("run_id"):
                raise SystemExit("verification_json run_id does not match run")
            if verification_data.get("phase") != 8:
                raise SystemExit("verification_json phase must be 8")
            json_agent_hashes = verification_data.get("agent_result_hashes")
            if not isinstance(json_agent_hashes, dict):
                raise SystemExit("verification_json agent_result_hashes must be an object")
            for hash_field, expected_hash in phase7_hashes.items():
                if json_agent_hashes.get(hash_field) != expected_hash:
                    raise SystemExit(f"verification_json agent_result_hashes {hash_field} mismatch")

            verified_at = utc_now()
            next_stage = "HERMES_VERIFIED" if result == "pass" else "REVISION_REQUIRED"
            record = {
                "result": result,
                "summary": controller_summary,
                "verification_json_status": json_status,
                "verification_json_summary": verification_json_summary,
                "verification_json": str(verification_paths["verification_json"]),
                "verification_json_sha256": verification_hashes["verification_json"],
                "log": str(verification_paths["log"]),
                "log_sha256": verification_hashes["log"],
                "verified_at": verified_at,
                "result_json_sha256": phase7_hashes["result_json_sha256"],
                "patch_sha256": phase7_hashes["patch_sha256"],
                "test_log_sha256": phase7_hashes["test_log_sha256"],
                "agent_result_hashes": phase7_hashes,
                "execution_enabled": False,
            }
            state["stage"] = next_stage
            state["hermes_verification"] = record
            event = self._event(
                state["run_id"],
                "HERMES_VERIFICATION_BOUND",
                previous_state=previous_stage,
                next_state=next_stage,
                result=result,
                summary=controller_summary,
                verification_json_status=json_status,
                verification_json_summary=verification_json_summary,
                verification_json_sha256=verification_hashes["verification_json"],
                log_sha256=verification_hashes["log"],
                result_json_sha256=phase7_hashes["result_json_sha256"],
                patch_sha256=phase7_hashes["patch_sha256"],
                test_log_sha256=phase7_hashes["test_log_sha256"],
                agent_result_hashes=phase7_hashes,
                execution_enabled=False,
                reason="phase8_hermes_verification_binding",
            )
            self._write_state(paths, state, event)
            append_jsonl(
                paths.run_dir / "verification_results.jsonl",
                {
                    "run_id": state["run_id"],
                    "result": result,
                    "summary": controller_summary,
                    "verification_json_status": json_status,
                    "verification_json_summary": verification_json_summary,
                    "verification_json": str(verification_paths["verification_json"]),
                    "verification_json_sha256": verification_hashes["verification_json"],
                    "log": str(verification_paths["log"]),
                    "log_sha256": verification_hashes["log"],
                    "verified_at": verified_at,
                    "agent_result_hashes": phase7_hashes,
                    "stage": next_stage,
                    "execution_enabled": False,
                },
            )
        return {
            "run_id": state["run_id"],
            "stage": next_stage,
            "result": result,
            "verification_json_sha256": verification_hashes["verification_json"],
            "log_sha256": verification_hashes["log"],
            "execution_enabled": False,
        }

    def build_review_packet(
        self,
        run_ref: str,
        *,
        patch: str,
        verification_json: str | None = None,
        test_log: str | None = None,
        base_ref: str | None = None,
    ) -> dict[str, Any]:
        paths, _ = self.load_state(run_ref)
        run_dir = paths.run_dir.resolve()
        with exclusive_lock(paths.run_lock_path):
            state = json.loads(paths.state_path.read_text(encoding="utf-8"))
            if state.get("review_packet"):
                raise SystemExit("review_packet already exists for this run")
            raw_patch_path = Path(patch)
            resolved_patch_path = raw_patch_path.resolve()
            if not is_relative_to_path(resolved_patch_path, run_dir):
                raise SystemExit("patch must be under run directory")
            patch_bytes = read_regular_file_no_symlink(raw_patch_path, resolved_patch_path, label="patch")
            try:
                patch_text = patch_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise SystemExit(f"patch is not valid UTF-8: {exc}") from exc
            patch_sha256 = hashlib.sha256(patch_bytes).hexdigest()

            parsed = parse_unified_diff(patch_text)
            changed_files = parsed["changed_files"]
            diff_stats = parsed["diff_stats"]
            secret_scan = scan_text_patterns(patch_text, SECRET_PATTERNS)
            dependency_scan = scan_text_patterns(patch_text, DEPENDENCY_PATTERNS)
            risk_tags, sensitive_files, context_hints, requires_deep = classify_review_risk(
                changed_files,
                patch_text,
                diff_stats,
                secret_scan,
                dependency_scan,
            )
            test_selection = select_review_tests(changed_files)

            verification_summary: dict[str, Any] | None = None
            verification_json_sha256: str | None = None
            if verification_json:
                raw_verification_path = Path(verification_json)
                resolved_verification_path = raw_verification_path.resolve()
                if not is_relative_to_path(resolved_verification_path, run_dir):
                    raise SystemExit("verification_json must be under run directory")
                verification_bytes = read_regular_file_no_symlink(raw_verification_path, resolved_verification_path, label="verification_json")
                verification_json_sha256 = hashlib.sha256(verification_bytes).hexdigest()
                try:
                    verification_data = json.loads(verification_bytes.decode("utf-8"))
                except UnicodeDecodeError as exc:
                    raise SystemExit(f"verification_json is not valid UTF-8: {exc}") from exc
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"verification_json is malformed JSON: {exc}") from exc
                if not isinstance(verification_data, dict):
                    raise SystemExit("verification_json must contain a JSON object")
                verification_summary = {
                    "status": verification_data.get("status"),
                    "summary": verification_data.get("summary"),
                    "commands_run_count": len(verification_data.get("commands_run") or []) if isinstance(verification_data.get("commands_run") or [], list) else None,
                    "sha256": verification_json_sha256,
                }

            test_log_summary: dict[str, Any] | None = None
            if test_log:
                raw_log_path = Path(test_log)
                resolved_log_path = raw_log_path.resolve()
                if not is_relative_to_path(resolved_log_path, run_dir):
                    raise SystemExit("test_log must be under run directory")
                log_bytes = read_regular_file_no_symlink(raw_log_path, resolved_log_path, label="test_log")
                try:
                    log_text = log_bytes.decode("utf-8", errors="replace")
                except Exception as exc:
                    raise SystemExit(f"test_log is not readable as text: {exc}") from exc
                test_log_summary = {
                    "sha256": hashlib.sha256(log_bytes).hexdigest(),
                    "line_count": len(log_text.splitlines()),
                }

            built_at = utc_now()
            packet = {
                "run_id": state["run_id"],
                "base_ref": base_ref,
                "built_at": built_at,
                "patch": str(resolved_patch_path),
                "patch_sha256": patch_sha256,
                "changed_files": changed_files,
                "diff_stats": diff_stats,
                "risk_tags": risk_tags,
                "sensitive_files": sensitive_files,
                "test_selection": test_selection,
                "verification_summary": verification_summary,
                "test_log_summary": test_log_summary,
                "secret_scan": secret_scan,
                "dependency_scan": dependency_scan,
                "requires_claude_deep_review": requires_deep,
                "context_expansion_hints": context_hints,
                "execution_enabled": False,
            }
            review_dir = paths.artifacts_dir / "hermes-review"
            packet_path = review_dir / "review-packet.json"
            atomic_write_json(packet_path, packet)
            packet_sha256 = sha256_file(packet_path)
            record = {
                "packet": str(packet_path),
                "packet_sha256": packet_sha256,
                "patch": str(resolved_patch_path),
                "patch_sha256": patch_sha256,
                "changed_files": changed_files,
                "risk_tags": risk_tags,
                "requires_claude_deep_review": requires_deep,
                "built_at": built_at,
                "execution_enabled": False,
            }
            state["review_packet"] = record
            event = self._event(
                state["run_id"],
                "REVIEW_PACKET_BUILT",
                previous_state=state.get("stage"),
                next_state=state.get("stage"),
                packet_sha256=packet_sha256,
                patch_sha256=patch_sha256,
                risk_tags=risk_tags,
                requires_claude_deep_review=requires_deep,
                reason="phase9_code_assisted_review_packet",
            )
            self._write_state(paths, state, event)
            append_jsonl(paths.run_dir / "review_packets.jsonl", {"run_id": state["run_id"], **record})
        return packet

def render_systemd_unit(
    state: dict[str, Any],
    *,
    agent_run_bin: str = "agent-run",
    heartbeat_interval: int = 30,
    timeout_seconds: int = 3600,
    sandbox: bool = False,
) -> str:
    run_id = state["run_id"]
    repo = state.get("repo") or "/"
    lines = [
        "[Unit]",
        f"Description=Hermes agent-run supervisor for {state.get('project_slug')}/{run_id}",
        "After=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={repo}",
        f"ExecStart={agent_run_bin} supervise {run_id} --heartbeat-interval {heartbeat_interval} --timeout-seconds {timeout_seconds}",
        "Restart=on-failure",
        "RestartSec=10",
        "TimeoutStopSec=30",
        "KillSignal=SIGTERM",
    ]
    if sandbox:
        policy = state.get("phase3_policy") or state.get("policy") or {}
        write_paths = [state.get("worktree"), state.get("artifacts_dir"), state.get("logs_dir")]
        lines.extend(
            [
                "NoNewPrivileges=yes",
                "PrivateTmp=yes",
                "ProtectSystem=strict",
                "ProtectHome=read-only",
                "RestrictSUIDSGID=yes",
                "LockPersonality=yes",
                "MemoryDenyWriteExecute=yes",
                "IPAddressDeny=any",
                f"ReadWritePaths={' '.join(str(p) for p in write_paths if p)}",
            ]
        )
        for target in policy.get("allowed_networks") or []:
            lines.append(f"IPAddressAllow={target}")
    lines.extend(["", "[Install]", "WantedBy=default.target", ""])
    return "\n".join(lines)


def print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))


def print_runs(states: list[dict[str, Any]]) -> None:
    if not states:
        print("No agent runs found.")
        return
    for state in states:
        print(
            f"{state.get('run_id')}\t{state.get('stage')}\t{state.get('project')}\t{state.get('task')}"
        )


def command_start(args: argparse.Namespace) -> int:
    store = RunStore()
    state = store.create_run(
        project=args.project,
        repo=args.repo,
        task=args.task,
        agent=args.agent,
        base_branch=args.base_branch,
        run_id=args.run_id,
    )
    if args.json:
        print_json(state)
    else:
        print(f"Created run: {state['run_id']}")
        print(f"Stage: {state['stage']}")
        print(f"Run dir: {state['run_dir']}")
        print("Execution: disabled in Phase 1 MVP (--no-execute enforced)")
    return 0


def command_list(args: argparse.Namespace) -> int:
    states = RunStore().list_runs(stage=args.state, project=args.project)
    if args.json:
        print_json(states)
    else:
        print_runs(states)
    return 0


def command_show(args: argparse.Namespace) -> int:
    _, state = RunStore().load_state(args.run_id)
    print_json(state)
    return 0


def command_artifacts(args: argparse.Namespace) -> int:
    summary = RunStore().artifact_status(args.run_id)
    print_json(summary)
    return 0


def command_artifact_attempt(args: argparse.Namespace) -> int:
    result = RunStore().create_artifact_attempt(args.run_id, agent=args.agent)
    print_json(result)
    return 0


def command_pending(args: argparse.Namespace) -> int:
    states = [state for state in RunStore().list_runs(project=args.project) if state.get("pending_decision")]
    if args.json:
        print_json(states)
    else:
        print_runs(states)
    return 0


def command_transition(args: argparse.Namespace) -> int:
    state = RunStore().transition(args.run_id, args.command, reason=args.reason)
    if args.json:
        print_json(state)
    else:
        print(f"{state['run_id']} -> {state['stage']}")
    return 0


def command_reconcile(args: argparse.Namespace) -> int:
    state = RunStore().reconcile(args.run_id)
    if args.json:
        print_json(state)
    else:
        print(f"{state['run_id']} reconciled at {state.get('last_reconciled_at')}")
        print_json(state.get("reconcile_summary", {}))
    return 0


def command_logs(args: argparse.Namespace) -> int:
    paths, _ = RunStore().load_state(args.run_id)
    if not paths.logs_dir.exists():
        print(f"No logs directory: {paths.logs_dir}")
        return 0
    candidates = sorted(p for p in paths.logs_dir.glob("*") if p.is_file())
    if args.stage:
        candidates = [p for p in candidates if args.stage.lower() in p.name.lower()]
    if not candidates:
        print(f"No logs found in {paths.logs_dir}")
        return 0
    for path in candidates:
        print(f"==> {path} <==")
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            print(f"failed to read: {exc}")
            continue
        for line in lines[-args.lines :]:
            print(line)
    return 0


def command_supervise(args: argparse.Namespace) -> int:
    store = RunStore()
    while True:
        state = store.heartbeat(
            args.run_id,
            heartbeat_interval=args.heartbeat_interval,
            timeout_seconds=args.timeout_seconds,
            lease_owner=args.lease_owner,
        )
        if args.json or args.once:
            print_json(state)
        if args.once or state.get("stage") in TERMINAL_STAGES:
            return 0
        time.sleep(args.heartbeat_interval)


def command_systemd_unit(args: argparse.Namespace) -> int:
    _, state = RunStore().load_state(args.run_id)
    print(
        render_systemd_unit(
            state,
            agent_run_bin=args.agent_run_bin,
            heartbeat_interval=args.heartbeat_interval,
            timeout_seconds=args.timeout_seconds,
            sandbox=args.command == "sandbox-unit",
        ),
        end="",
    )
    return 0


def command_policy(args: argparse.Namespace) -> int:
    result = RunStore().policy_check(args.run_id, operation=args.operation, path=args.path, target=args.target, policy_file=args.policy_file)
    print_json(result)
    return 0


def command_scan(args: argparse.Namespace) -> int:
    print_json(RunStore().security_scan(args.run_id, file_path=args.file, kind=args.kind))
    return 0


def command_record_event(args: argparse.Namespace) -> int:
    result = RunStore().record_event(
        args.run_id,
        args.event_id,
        stage=args.stage,
        attempt=args.attempt,
        event_type=args.event_type,
    )
    print_json(result)
    return 0


def command_webhook_check(args: argparse.Namespace) -> int:
    print_json(RunStore().webhook_check(args.run_id, payload=args.payload, timestamp=args.timestamp, nonce=args.nonce, signature=args.signature, secret=args.secret, max_skew_seconds=args.max_skew_seconds))
    return 0


def command_reconcile_all(args: argparse.Namespace) -> int:
    print_json(RunStore().reconcile_all(project=args.project))
    return 0


def command_review_bind(args: argparse.Namespace) -> int:
    print_json(RunStore().bind_review(args.run_id, agent=args.agent, attempt=args.attempt, patch_path=args.patch, brief_path=args.brief))
    return 0


def command_notify_plan(args: argparse.Namespace) -> int:
    print_json(RunStore().plan_notification(args.run_id, channel=args.channel, event=args.event, message=args.message))
    return 0


def command_budget_check(args: argparse.Namespace) -> int:
    print_json(RunStore().budget_check(args.run_id, revisions=args.revisions, agent_calls=args.agent_calls, diff_lines=args.diff_lines, max_revisions=args.max_revisions, max_agent_calls=args.max_agent_calls, max_diff_lines=args.max_diff_lines))
    return 0


def command_verify_gate(args: argparse.Namespace) -> int:
    print_json(RunStore().verify_gate(args.run_id, result=args.result, summary=args.summary or ""))
    return 0


def command_review_gate(args: argparse.Namespace) -> int:
    print_json(RunStore().review_gate(args.run_id, decision=args.decision, summary=args.summary or ""))
    return 0


def command_deploy_plan(args: argparse.Namespace) -> int:
    print_json(RunStore().bind_deployment_plan(args.run_id, service=args.service, environment=args.environment, plan_path=args.plan, previous_version=args.previous_version, rollback_command=args.rollback_command, smoke_command=args.smoke_command))
    return 0


def command_deploy_lock(args: argparse.Namespace) -> int:
    print_json(RunStore().create_deploy_lock(args.run_id, service=args.service))
    return 0


def command_request_deploy(args: argparse.Namespace) -> int:
    print_json(RunStore().request_deploy_decision(args.run_id, operation=args.operation, risk=args.risk, reason=args.reason or ""))
    return 0


def command_smoke_result(args: argparse.Namespace) -> int:
    print_json(RunStore().record_smoke_result(args.run_id, result=args.result, summary=args.summary or ""))
    return 0


def command_monitor_window(args: argparse.Namespace) -> int:
    print_json(RunStore().record_monitor_window(args.run_id, minutes=args.minutes, summary=args.summary or ""))
    return 0


def command_agent_plan(args: argparse.Namespace) -> int:
    print_json(RunStore().record_agent_plan(args.run_id, agent=args.agent, command=args.agent_command, args=args.arg, env=args.env))
    return 0


def command_preflight(args: argparse.Namespace) -> int:
    print_json(RunStore().execution_preflight(args.run_id))
    return 0


def command_execution_intent(args: argparse.Namespace) -> int:
    print_json(RunStore().request_execution_intent(args.run_id, agent=args.agent, risk=args.risk, reason=args.reason or ""))
    return 0


def command_approve_execution(args: argparse.Namespace) -> int:
    print_json(RunStore().approve_execution(args.run_id, intent_id=args.intent_id, token=args.token))
    return 0


def command_execution_command(args: argparse.Namespace) -> int:
    print_json(RunStore().execution_command(args.run_id))
    return 0


def command_execute_agent(args: argparse.Namespace) -> int:
    print_json(RunStore().execute_agent(args.run_id, confirm_plan_sha256=args.confirm_plan_sha256, lease_owner=args.lease_owner))
    return 0


def command_agent_finish(args: argparse.Namespace) -> int:
    print_json(RunStore().finish_agent(args.run_id, pid=args.pid, process_binding=args.process_binding, exit_code=args.exit_code, result_json=args.result_json, patch=args.patch, test_log=args.test_log))
    return 0


def command_verification_bind(args: argparse.Namespace) -> int:
    print_json(RunStore().bind_verification(args.run_id, result=args.result, summary=args.summary, verification_json=args.verification_json, log=args.log))
    return 0


def command_review_packet(args: argparse.Namespace) -> int:
    print_json(RunStore().build_review_packet(args.run_id, patch=args.patch, verification_json=args.verification_json, test_log=args.test_log, base_ref=args.base_ref))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Persistent local runner control for Hermes agent orchestration")
    parser.add_argument("--json", action="store_true", help="Output JSON where supported")
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start", help="Create a durable run without executing agents in Phase 1")
    start.add_argument("--project", required=True)
    start.add_argument("--repo", required=True)
    start.add_argument("--task", required=True)
    start.add_argument("--agent", default="codex")
    start.add_argument("--base-branch", default="main")
    start.add_argument("--run-id")
    start.add_argument("--no-execute", action="store_true", help="Accepted for explicit safety; execution is disabled in Phase 1")
    start.set_defaults(func=command_start)

    list_cmd = sub.add_parser("list", help="List durable runs")
    list_cmd.add_argument("--state")
    list_cmd.add_argument("--project")
    list_cmd.set_defaults(func=command_list)

    for name in ("show", "status"):
        show = sub.add_parser(name, help="Show a run state")
        show.add_argument("run_id")
        show.set_defaults(func=command_show)

    artifacts = sub.add_parser("artifacts", help="Validate artifact manifest and completion marker")
    artifacts.add_argument("run_id")
    artifacts.set_defaults(func=command_artifacts)

    artifact_attempt = sub.add_parser("artifact-attempt", help="Create a versioned artifact attempt directory without executing agents")
    artifact_attempt.add_argument("run_id")
    artifact_attempt.add_argument("--agent")
    artifact_attempt.set_defaults(func=command_artifact_attempt)

    pending = sub.add_parser("pending", help="List runs waiting for a human decision")
    pending.add_argument("--project")
    pending.set_defaults(func=command_pending)

    for name in ("pause", "continue", "abort"):
        cmd = sub.add_parser(name, help=f"{name} a run")
        cmd.add_argument("run_id")
        cmd.add_argument("--reason")
        cmd.set_defaults(func=command_transition)

    for name in ("recover", "reconcile"):
        cmd = sub.add_parser(name, help="Reconcile run state without dangerous side effects")
        cmd.add_argument("run_id")
        cmd.set_defaults(func=command_reconcile)

    logs = sub.add_parser("logs", help="Show recent run logs")
    logs.add_argument("run_id")
    logs.add_argument("--stage")
    logs.add_argument("--lines", type=int, default=80)
    logs.set_defaults(func=command_logs)

    supervise = sub.add_parser("supervise", help="Write supervisor heartbeat/lease metadata without executing agents")
    supervise.add_argument("run_id")
    supervise.add_argument("--once", action="store_true")
    supervise.add_argument("--heartbeat-interval", type=int, default=30)
    supervise.add_argument("--timeout-seconds", type=int, default=3600)
    supervise.add_argument("--lease-owner")
    supervise.set_defaults(func=command_supervise)

    for name in ("systemd-unit", "sandbox-unit"):
        unit = sub.add_parser(name, help="Print a systemd --user service unit for the supervisor")
        unit.add_argument("run_id")
        unit.add_argument("--agent-run-bin", default="agent-run")
        unit.add_argument("--heartbeat-interval", type=int, default=30)
        unit.add_argument("--timeout-seconds", type=int, default=3600)
        unit.set_defaults(func=command_systemd_unit)

    for name in ("policy", "check-policy"):
        policy = sub.add_parser(name, help="Check no-execute sandbox policy without executing anything")
        policy.add_argument("run_id")
        policy.add_argument("--operation", required=True)
        policy.add_argument("--path")
        policy.add_argument("--target")
        policy.add_argument("--policy-file")
        policy.set_defaults(func=command_policy)

    scan = sub.add_parser("scan", help="Scan patch/log/artifact text for secrets and dependency risks without modifying files")
    scan.add_argument("run_id")
    scan.add_argument("--file", required=True)
    scan.add_argument("--kind", default="artifact")
    scan.set_defaults(func=command_scan)

    record = sub.add_parser("record-event", help="Record an external event idempotently without executing agents")
    record.add_argument("run_id")
    record.add_argument("event_id")
    record.add_argument("--stage")
    record.add_argument("--attempt", type=int)
    record.add_argument("--event-type", default="EXTERNAL_EVENT")
    record.set_defaults(func=command_record_event)

    webhook = sub.add_parser("webhook-check", help="Verify webhook HMAC/timestamp/nonce without executing callbacks")
    webhook.add_argument("run_id")
    webhook.add_argument("--payload", required=True)
    webhook.add_argument("--timestamp", required=True)
    webhook.add_argument("--nonce", required=True)
    webhook.add_argument("--signature", required=True)
    webhook.add_argument("--secret", required=True)
    webhook.add_argument("--max-skew-seconds", type=int, default=300)
    webhook.set_defaults(func=command_webhook_check)

    reconcile_all = sub.add_parser("reconcile-all", help="Scan and reconcile non-terminal runs without executing agents")
    reconcile_all.add_argument("--project")
    reconcile_all.set_defaults(func=command_reconcile_all)

    review = sub.add_parser("review-bind", help="Bind review metadata to patch/brief hashes without starting a reviewer")
    review.add_argument("run_id")
    review.add_argument("--agent", required=True)
    review.add_argument("--attempt", type=int, required=True)
    review.add_argument("--patch", required=True)
    review.add_argument("--brief", required=True)
    review.set_defaults(func=command_review_bind)

    notify = sub.add_parser("notify-plan", help="Plan notification fingerprint/backoff without sending")
    notify.add_argument("run_id")
    notify.add_argument("--channel", required=True)
    notify.add_argument("--event", required=True)
    notify.add_argument("--message", required=True)
    notify.set_defaults(func=command_notify_plan)

    budget = sub.add_parser("budget-check", help="Check run budget without stopping execution")
    budget.add_argument("run_id")
    budget.add_argument("--revisions", type=int, required=True)
    budget.add_argument("--agent-calls", type=int, required=True)
    budget.add_argument("--diff-lines", type=int, required=True)
    budget.add_argument("--max-revisions", type=int, default=3)
    budget.add_argument("--max-agent-calls", type=int, default=8)
    budget.add_argument("--max-diff-lines", type=int, default=1000)
    budget.set_defaults(func=command_budget_check)

    verify = sub.add_parser("verify-gate", help="Record Hermes verification gate result without executing agents")
    verify.add_argument("run_id")
    verify.add_argument("--result", required=True, choices=("pass", "fail"))
    verify.add_argument("--summary")
    verify.set_defaults(func=command_verify_gate)

    review_gate = sub.add_parser("review-gate", help="Record reviewer gate decision without starting a reviewer")
    review_gate.add_argument("run_id")
    review_gate.add_argument("--decision", required=True)
    review_gate.add_argument("--summary")
    review_gate.set_defaults(func=command_review_gate)

    deploy_plan = sub.add_parser("deploy-plan", help="Bind a deployment plan without deploying")
    deploy_plan.add_argument("run_id")
    deploy_plan.add_argument("--service", required=True)
    deploy_plan.add_argument("--environment", required=True)
    deploy_plan.add_argument("--plan", required=True)
    deploy_plan.add_argument("--previous-version", required=True)
    deploy_plan.add_argument("--rollback-command", required=True)
    deploy_plan.add_argument("--smoke-command", required=True)
    deploy_plan.set_defaults(func=command_deploy_plan)

    deploy_lock = sub.add_parser("deploy-lock", help="Create an auditable deploy lock without deploying")
    deploy_lock.add_argument("run_id")
    deploy_lock.add_argument("--service", required=True)
    deploy_lock.set_defaults(func=command_deploy_lock)

    request_deploy = sub.add_parser("request-deploy", help="Request human confirmation for a high-risk deployment operation")
    request_deploy.add_argument("run_id")
    request_deploy.add_argument("--operation", required=True, choices=("deploy", "rollback", "db_migration", "git_force_push", "git_push"))
    request_deploy.add_argument("--risk", required=True, choices=("R3", "R4"))
    request_deploy.add_argument("--reason")
    request_deploy.set_defaults(func=command_request_deploy)

    smoke = sub.add_parser("smoke-result", help="Record deployment smoke result without running smoke commands")
    smoke.add_argument("run_id")
    smoke.add_argument("--result", required=True, choices=("pass", "fail"))
    smoke.add_argument("--summary")
    smoke.set_defaults(func=command_smoke_result)

    monitor = sub.add_parser("monitor-window", help="Record post-deploy monitor window metadata without monitoring externally")
    monitor.add_argument("run_id")
    monitor.add_argument("--minutes", type=int, required=True)
    monitor.add_argument("--summary")
    monitor.set_defaults(func=command_monitor_window)

    agent_plan = sub.add_parser("agent-plan", help="Record a future Codex/Claude execution plan without executing it")
    agent_plan.add_argument("run_id")
    agent_plan.add_argument("--agent", required=True, choices=("codex", "claude"))
    agent_plan.add_argument("--command", dest="agent_command", required=True)
    agent_plan.add_argument("--arg", action="append", default=[])
    agent_plan.add_argument("--env", action="append", default=[])
    agent_plan.set_defaults(func=command_agent_plan)

    preflight = sub.add_parser("preflight", help="Check execution readiness without starting agents")
    preflight.add_argument("run_id")
    preflight.set_defaults(func=command_preflight)

    intent = sub.add_parser("execution-intent", help="Request low-risk execution approval without starting agents")
    intent.add_argument("run_id")
    intent.add_argument("--agent", required=True, choices=("codex", "claude"))
    intent.add_argument("--risk", required=True, choices=("R1", "R2"))
    intent.add_argument("--reason")
    intent.set_defaults(func=command_execution_intent)

    approve = sub.add_parser("approve-execution", help="Record execution approval without starting agents")
    approve.add_argument("run_id")
    approve.add_argument("--intent-id", required=True)
    approve.add_argument("--token", required=True)
    approve.set_defaults(func=command_approve_execution)

    exec_command = sub.add_parser("execution-command", help="Print normalized future execution command without executing it")
    exec_command.add_argument("run_id")
    exec_command.set_defaults(func=command_execution_command)

    execute_agent = sub.add_parser("execute-agent", help="Launch an approved Codex/Claude plan after explicit digest confirmation")
    execute_agent.add_argument("run_id")
    execute_agent.add_argument("--confirm-plan-sha256", required=True)
    execute_agent.add_argument("--lease-owner")
    execute_agent.set_defaults(func=command_execute_agent)

    agent_finish = sub.add_parser("agent-finish", help="Record agent completion and bind artifacts without waiting or killing")
    agent_finish.add_argument("run_id")
    agent_finish.add_argument("--pid", type=int, required=True)
    agent_finish.add_argument("--process-binding", required=True)
    agent_finish.add_argument("--exit-code", type=int, required=True)
    agent_finish.add_argument("--result-json", required=True)
    agent_finish.add_argument("--patch", required=True)
    agent_finish.add_argument("--test-log", required=True)
    agent_finish.set_defaults(func=command_agent_finish)

    verification_bind = sub.add_parser("verification-bind", help="Bind externally produced Hermes verification evidence without running it")
    verification_bind.add_argument("run_id")
    verification_bind.add_argument("--result", required=True, choices=("pass", "fail", "blocked"))
    verification_bind.add_argument("--summary", required=True)
    verification_bind.add_argument("--verification-json", required=True)
    verification_bind.add_argument("--log", required=True)
    verification_bind.set_defaults(func=command_verification_bind)

    review_packet = sub.add_parser("review-packet", help="Build a code-assisted review packet without executing tests or agents")
    review_packet.add_argument("run_id")
    review_packet.add_argument("--patch", required=True)
    review_packet.add_argument("--verification-json")
    review_packet.add_argument("--test-log")
    review_packet.add_argument("--base-ref")
    review_packet.set_defaults(func=command_review_packet)
    return parser


def _normalize_dash_args(argv: list[str] | None) -> list[str]:
    if argv is None:
        argv = sys.argv[1:]
    normalized: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == "--arg" and index + 1 < len(argv):
            normalized.append(f"--arg={argv[index + 1]}")
            index += 2
        else:
            normalized.append(argv[index])
            index += 1
    return normalized


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_normalize_dash_args(argv))
    try:
        return args.func(args)
    except BrokenPipeError:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
