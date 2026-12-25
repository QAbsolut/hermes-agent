"""A terminated headless/gateway session must actually stop.

Issue #77: a ``hermes chat -q ... --format stream-json`` run is a finite gateway viewer. Killing its
CLI process used to leave the gateway session executing: a long tool call kept running and the
model kept being called (and billed) after the engine had already declared the run failed. These
tests run a real local gateway and a loopback model peer:

* SIGTERM on the CLI cancels the gateway admission, kills the foreground tool subprocess, leaves no
  further model calls and reports the terminal state in the stream-json ``result``.
* SIGKILL (a crashed engine / wrapper) makes the owner stop the headless session on disconnect: it
  interrupts the turn, kills the session's background tool process and ends the session row.
* ``hermes sessions stop`` is the explicit stop path: it cancels a live headless run, reports the
  terminal state and the waiting CLI exits with the interrupted contract.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shlex
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import cast

import pytest

from tests.fixtures.child_env import hermes_child_env
from tests.gateway.fixtures.local_recovery_probe import daemon
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux")

TOOL_PROMPT = "RUN_LONG_TOOL"
_BG_PROMPT = "RUN_LONG_BACKGROUND_TOOL"
_GRACE_OBSERVATION_S = 1.5


class _Peer(ThreadingHTTPServer):
    daemon_threads = True
    requests: list[dict]
    first_calls: int
    followup_calls: int
    command: str
    background: bool
    block_followup: bool
    blocked: threading.Event
    release: threading.Event


class _Model(BaseHTTPRequestHandler):
    """First user turn calls the terminal tool; a later turn is a second model call (should not run)."""

    def log_message(self, format, *args):
        pass

    def _tool_call_message(self, srv: _Peer) -> dict:
        args = {"command": srv.command, "timeout": 120}
        if srv.background:
            args["background"] = True
        return {"role": "assistant", "content": None,
                "tool_calls": [{"id": "long-tool-1", "index": 0, "type": "function",
                                "function": {"name": "terminal", "arguments": json.dumps(args)}}]}

    def do_POST(self):
        srv = cast(_Peer, self.server)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = body.get("messages") or [{"role": "system"}]
        srv.requests.append(body)
        last = messages[-1]
        prompt = str(last.get("content") or "") if isinstance(last.get("content"), str) else ""
        if last.get("role") == "user" and (TOOL_PROMPT in prompt or _BG_PROMPT in prompt):
            srv.first_calls += 1
            message = self._tool_call_message(srv)
            finish = "tool_calls"
        elif any(m.get("role") == "tool" for m in messages):
            # A headless run that was stopped must never make it here after the grace window.
            srv.followup_calls += 1
            if srv.block_followup:
                srv.blocked.set()
                srv.release.wait(60)
            message = {"role": "assistant", "content": "MODEL_CALL_AFTER_TOOL"}
            finish = "stop"
        else:
            # Startup metadata/context probes are not turn calls.
            message = {"role": "assistant", "content": "PROBE_OK"}
            finish = "stop"
        choice = {"index": 0, "delta": message, "finish_reason": finish}
        frame = {"id": "headless-local", "model": "m", "choices": [choice],
                 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        if body.get("stream"):
            payload = ("data: " + json.dumps(frame) + "\n\ndata: [DONE]\n\n").encode()
            kind = "text/event-stream"
        else:
            choice["message"] = choice.pop("delta")
            payload, kind = json.dumps(frame).encode(), "application/json"
        try:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _tool_command(tick_path: Path) -> str:
    code = (
        "import pathlib, time\n"
        f"p = pathlib.Path({str(tick_path)!r})\n"
        "end = time.time() + 120\n"
        "while time.time() < end:\n"
        "    p.write_text(str(time.time_ns()))\n"
        "    time.sleep(0.05)\n"
    )
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


def _rows(home: Path, sql: str, args=()):
    with closing(sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True)) as db:
        return db.execute(sql, args).fetchall()


@contextmanager
def _headless_gateway(tmp_path: Path, *, background: bool = False, block_followup: bool = False):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    tick = tmp_path / "tool_ticks.txt"
    peer = _Peer(("127.0.0.1", 0), _Model)
    peer.requests = []
    peer.first_calls = peer.followup_calls = 0
    peer.command = _tool_command(tick)
    peer.background = background
    peer.block_followup = block_followup
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{peer.server_port}/v1"
    (home / "config.yaml").write_text(json.dumps({
        "gateway": {"multiplex_profiles": False},
        "model": {"provider": "custom", "default": "m", "base_url": url},
        "auxiliary": {"title_generation": {"enabled": False}},
        "platform_toolsets": {"cli": ["terminal"]},
        # The loopback tool command is a plain shell loop: keep the approval classifier off this
        # fixture's fake model peer. Product approval/sandbox defaults are untouched.
        "approvals": {"mode": "off"},
    }))
    env = hermes_child_env(("PATH", "LANG", "TZ"))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=url, PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1")
    try:
        with daemon(root, home, env, barrier=False) as (_owner, _desc):
            yield root, home, env, peer, tick
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)


@contextmanager
def _headless_cli(root: Path, env: dict, prompt: str = TOOL_PROMPT):
    proc = subprocess.Popen(
        [sys.executable, "-m", "hermes_cli.main", "chat", "-q", prompt, "--format", "stream-json"],
        cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


def _wait_tool_running(tick: Path, *, second_call: bool = False, peer=None):
    wait_until(lambda: tick.exists() and tick.read_text().strip(), timeout=90, what="the tool subprocess to tick")
    if second_call:
        wait_until(lambda: peer.followup_calls >= 1, timeout=90, what="the follow-up model request")


def _wait_ticks_stopped(tick: Path, *, timeout: float = 30.0, quiet_for: float = 1.0) -> str:
    """Return the tick value once the tool subprocess hasn't touched the file for *quiet_for* s."""
    deadline = time.monotonic() + timeout
    last = tick.read_text() if tick.exists() else ""
    stable_since = time.monotonic()
    while time.monotonic() < deadline:
        current = tick.read_text() if tick.exists() else ""
        if current != last:
            last, stable_since = current, time.monotonic()
        elif time.monotonic() - stable_since >= quiet_for:
            return current
        time.sleep(0.05)
    raise AssertionError(f"tool subprocess kept ticking after the stop grace: {last!r}")


def _stream_events(stdout: str):
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def _assert_no_further_activity(peer, tick: Path):
    calls, ticks = peer.first_calls + peer.followup_calls, tick.read_text()
    time.sleep(_GRACE_OBSERVATION_S)  # health: allow HX013 -- a fixed window proves the absence of post-stop calls/ticks
    assert peer.first_calls + peer.followup_calls == calls, "the model was called after the session was stopped"
    assert tick.read_text() == ticks, "the tool subprocess kept running after the session was stopped"


def test_sigterm_terminates_headless_turn_and_reports_terminal_state(tmp_path):
    with _headless_gateway(tmp_path) as (root, home, env, peer, tick):
        with _headless_cli(root, env) as proc:
            _wait_tool_running(tick)
            proc.send_signal(signal.SIGTERM)
            stdout, _stderr = proc.communicate(timeout=30)
        assert proc.returncode == 143, proc.returncode
        events = _stream_events(stdout)
        assert events and events[0]["type"] == "system" and events[0]["subtype"] == "init"
        terminal = events[-1]
        assert terminal["type"] == "result" and terminal["exit_code"] == 143, terminal
        assert terminal["status"] == "interrupted" and terminal["outcome"] == "interrupted", terminal
        assert terminal["signal"] == int(signal.SIGTERM), terminal
        assert peer.first_calls == 1 and peer.followup_calls == 0, (peer.first_calls, peer.followup_calls)
        assert _rows(home, "SELECT status, outcome FROM session_admissions") == [("terminal", "interrupted")]
        _wait_ticks_stopped(tick)
        _assert_no_further_activity(peer, tick)


def test_killed_cli_disconnect_stops_background_tool_and_ends_session(tmp_path):
    with _headless_gateway(tmp_path, background=True, block_followup=True) as (root, home, env, peer, tick):
        with _headless_cli(root, env, prompt=_BG_PROMPT) as proc:
            _wait_tool_running(tick, second_call=True, peer=peer)
            assert peer.blocked.is_set()
            proc.kill()
            proc.wait(timeout=10)
        wait_until(lambda: _rows(home, "SELECT status, outcome FROM session_admissions") ==
                   [("terminal", "interrupted")], timeout=30, what="the headless admission to be stopped")
        wait_until(lambda: _rows(home, "SELECT end_reason FROM sessions") == [("ws_orphan_reap",)],
                   timeout=30, what="the headless session row to end")
        assert peer.first_calls == 1 and peer.followup_calls == 1, (peer.first_calls, peer.followup_calls)
        _wait_ticks_stopped(tick)
        _assert_no_further_activity(peer, tick)


def test_sessions_stop_cancels_live_headless_turn_and_reports_terminal_state(tmp_path):
    with _headless_gateway(tmp_path) as (root, home, env, peer, tick):
        with _headless_cli(root, env) as proc:
            _wait_tool_running(tick)
            session_id = _rows(home, "SELECT id FROM sessions ORDER BY started_at DESC LIMIT 1")[0][0]
            stopped = subprocess.run(
                [sys.executable, "-m", "hermes_cli.main", "sessions", "stop", session_id],
                cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
                check=False)
            assert stopped.returncode == 0, stopped.stdout + stopped.stderr
            assert "terminal" in stopped.stdout and "interrupted" in stopped.stdout, stopped.stdout
            stdout, _stderr = proc.communicate(timeout=30)
        assert proc.returncode == 130, proc.returncode
        events = _stream_events(stdout)
        assert events[-1]["type"] == "result" and events[-1]["exit_code"] == 130, events[-1]
        assert peer.first_calls == 1 and peer.followup_calls == 0, (peer.first_calls, peer.followup_calls)
        _wait_ticks_stopped(tick)
        _assert_no_further_activity(peer, tick)


# --- Disconnect classification: only the finite (headless) work in flight is stopped -------------


def _admission_row(sid: str, admission_id: str, status: str, *, finite=None, generation=None, seq=1,
                   card=False):
    from persistence.authority.admissions import AdmissionRecord
    payload = {"text": admission_id}
    if finite is not None:
        payload["finite"] = finite
    if card:
        payload["kanban_card_v1"] = {"board": "default", "task_id": "t_1", "run_id": 1}
    return AdmissionRecord(seq=seq, admission_id=admission_id, request_id="req-" + admission_id,
                           principal_id="owner", target_session_id=sid, payload=payload, intent="queue",
                           status=status, outcome=None, owner_epoch=1, generation=generation)


class _FakeAdmissions:
    def __init__(self, rows):
        self.rows = list(rows)

    def list(self, *, session_id: str, pending_only: bool = True):
        return [row for row in self.rows
                if row.target_session_id == session_id and (not pending_only or row.status != "terminal")]


class _FakeBindings:
    def __init__(self, source: str):
        self.source = source

    def receipt(self, session_id: str):
        return SimpleNamespace(policy={"source": self.source})


class _FakeAuthority:
    def __init__(self, sid: str, *, source: str, rows):
        self.profile_id = "/tmp/owner"
        self.sessions = {sid: SimpleNamespace(
            source=SimpleNamespace(user_id="owner"), route="local:owner", subscribers={})}
        self.admissions = _FakeAdmissions(rows)
        self.persistence = SimpleNamespace(admissions=self.admissions, bindings=_FakeBindings(source))
        self.interrupts = []
        self.cancels = []

    def _handle(self, ref):
        started = [row for row in self.admissions.rows if row.status == "started"]
        generation = started[0].generation if started else 1
        return SimpleNamespace(execution_state="running" if started else "idle",
                               execution_generation=generation)

    async def interrupt(self, actor, ref, generation):
        self.interrupts.append((ref.session_id, generation))

    async def cancel_queued(self, actor, ref, admission_id):
        self.cancels.append(admission_id)
        for index, row in enumerate(self.admissions.rows):
            if row.admission_id == admission_id:
                from persistence.authority.admissions import AdmissionRecord
                self.admissions.rows[index] = AdmissionRecord(
                    seq=row.seq, admission_id=row.admission_id, request_id=row.request_id,
                    principal_id=row.principal_id, target_session_id=row.target_session_id,
                    payload=row.payload, intent=row.intent, status="terminal", outcome="cancelled",
                    owner_epoch=row.owner_epoch, generation=row.generation)


@pytest.fixture
def _stop_recorders(monkeypatch):
    import gateway.session_ancillary as ancillary
    import gateway.session_viewer_close as viewer_close
    stopped, closed = [], []

    async def stop_owned_processes(authority, ref, *, source):
        stopped.append((ref.session_id, source))
        return {"killed": 0, "delegations": 0}

    async def close_viewer_session(authority, session_id, reason):
        closed.append((session_id, reason))

    async def interrupt_generation(authority, actor, ref, generation):
        await authority.interrupt(actor, ref, generation)

    from gateway import session_headless
    monkeypatch.setattr(ancillary, "stop_owned_processes", stop_owned_processes)
    monkeypatch.setattr(viewer_close, "close_viewer_session", close_viewer_session)
    monkeypatch.setattr(session_headless, "_interrupt_generation", interrupt_generation)
    return stopped, closed


@pytest.mark.asyncio
async def test_interactive_detach_of_oneshot_created_session_is_not_a_headless_stop(_stop_recorders):
    """A session created by ``chat -q`` (frozen source ``oneshot``) whose running turn was submitted
    interactively keeps the documented detach-and-continue behavior."""
    from gateway.session_headless import stop_disconnected_headless
    stopped, closed = _stop_recorders
    sid = "sid-oneshot"
    authority = _FakeAuthority(sid, source="oneshot", rows=[
        _admission_row(sid, "interactive", "started", finite=False, generation=2, seq=1)])

    assert await stop_disconnected_headless(authority, sid) is False
    assert authority.interrupts == [] and authority.cancels == []
    assert stopped == [] and closed == []


@pytest.mark.asyncio
async def test_finite_admission_behind_interactive_turn_stops_only_that_admission(_stop_recorders):
    """An interactive session hosting a finite ``chat -q --resume`` admission stops the finite row
    when its viewer vanishes, but leaves the interactive turn actually running untouched."""
    from gateway.session_headless import stop_disconnected_headless
    stopped, closed = _stop_recorders
    sid = "sid-cli"
    authority = _FakeAuthority(sid, source="cli", rows=[
        _admission_row(sid, "interactive", "started", finite=False, generation=3, seq=1),
        _admission_row(sid, "finite", "queued", finite=True, seq=2)])

    assert await stop_disconnected_headless(authority, sid) is False
    assert authority.cancels == ["finite"]
    assert authority.interrupts == []
    assert stopped == [] and closed == []


@pytest.mark.asyncio
async def test_finite_running_turn_is_interrupted_and_the_session_closed(_stop_recorders):
    """The headless case: a running finite admission is interrupted, its processes stopped and the
    session row closed through the viewer-close path."""
    from gateway.session_headless import stop_disconnected_headless
    stopped, closed = _stop_recorders
    sid = "sid-finite"
    authority = _FakeAuthority(sid, source="cli", rows=[
        _admission_row(sid, "finite", "started", finite=True, generation=4, seq=1)])

    assert await stop_disconnected_headless(authority, sid) is True
    assert authority.interrupts == [(sid, 4)] and authority.cancels == []
    assert stopped == [(sid, "headless_stop")]
    assert closed == [(sid, "ws_orphan_reap")]


@pytest.mark.asyncio
async def test_kanban_card_disconnect_keeps_the_attempt_alive(_stop_recorders):
    """A Kanban card session is finite but not headless: a dropped worker socket is a transport
    event, so the owner keeps the admission for the worker to redial (ordinary orphan grace)."""
    from gateway.session_headless import stop_disconnected_headless
    stopped, closed = _stop_recorders
    sid = "sid-card"
    authority = _FakeAuthority(sid, source="kanban", rows=[
        _admission_row(sid, "card", "started", finite=True, generation=5, seq=1, card=True)])

    assert await stop_disconnected_headless(authority, sid) is False
    assert authority.interrupts == [] and authority.cancels == []
    assert stopped == [] and closed == []


@pytest.mark.asyncio
async def test_card_marked_finite_row_is_not_headless_even_without_kanban_source(_stop_recorders):
    """The producer marker alone excludes a card attempt from the headless classification."""
    from gateway.session_headless import stop_disconnected_headless
    stopped, closed = _stop_recorders
    sid = "sid-card-marked"
    authority = _FakeAuthority(sid, source="cli", rows=[
        _admission_row(sid, "card", "started", finite=True, generation=6, seq=1, card=True),
        _admission_row(sid, "cli", "queued", finite=True, seq=2)])

    assert await stop_disconnected_headless(authority, sid) is False
    assert authority.cancels == ["cli"]
    assert authority.interrupts == []
    assert stopped == [] and closed == []
