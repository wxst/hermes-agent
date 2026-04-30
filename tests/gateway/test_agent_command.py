from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=_make_source(), message_id="m1")


def _make_runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(
        emit=AsyncMock(),
        emit_collect=AsyncMock(return_value=[]),
        loaded_hooks=False,
    )

    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._session_db = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock()
    runner._capture_gateway_honcho_if_configured = lambda *args, **kwargs: None
    runner._emit_gateway_run_progress = AsyncMock()
    return runner


@pytest.mark.asyncio
async def test_agent_command_start_creates_no_execute_run(monkeypatch, tmp_path):
    import gateway.run as gateway_run

    hermes_home = tmp_path / "hermes_home"
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    runner = _make_runner()
    runner._run_agent = AsyncMock(
        side_effect=AssertionError("/agent command leaked through to the LLM")
    )

    result = await runner._handle_message(
        _make_event(
            f'/agent start --project demo --repo "{repo}" --task "tg smoke" --run-id tg-run'
        )
    )

    assert "✅ Created agent run `tg-run`" in result
    assert "Stage: `BRIEF_READY`" in result
    assert "Execution: `disabled`" in result
    assert (hermes_home / "agent-runs" / "demo" / "tg-run" / "state.json").exists()
    runner._run_agent.assert_not_called()


@pytest.mark.asyncio
async def test_agent_command_status_and_policy_are_no_execute(monkeypatch, tmp_path):
    import gateway.run as gateway_run
    from hermes_cli.agent_run import RunStore

    hermes_home = tmp_path / "hermes_home"
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    created = RunStore(home=hermes_home).create_run(
        project="demo",
        repo=str(repo),
        task="policy from tg",
        run_id="policy-tg-run",
    )

    runner = _make_runner()
    runner._run_agent = AsyncMock(
        side_effect=AssertionError("/agent command leaked through to the LLM")
    )

    status = await runner._handle_message(_make_event("/agent status policy-tg-run"))
    assert "Run: `policy-tg-run`" in status
    assert "Stage: `BRIEF_READY`" in status

    policy = await runner._handle_message(
        _make_event('/agent policy policy-tg-run --operation git_push')
    )
    assert "Policy: `block`" in policy
    assert "Requires human: `true`" in policy
    assert (hermes_home / "agent-runs" / "demo" / "policy-tg-run" / "policy_checks.jsonl").exists()
    assert created["execution_enabled"] is False
    runner._run_agent.assert_not_called()
