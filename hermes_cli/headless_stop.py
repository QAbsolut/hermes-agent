"""Stop path for a finite (headless) CLI run: cancel on a signal and report terminal state.

A finite ``hermes chat -q ... --format stream-json`` / ``-z`` / ``--oneshot`` run is a gateway
viewer with no person who will re-attach. Ending that process must end its accepted work: on
SIGINT/SIGTERM/SIGHUP cancel the active admission (``prompt.cancel``), kill the session's background
tool processes and async delegations (``process.stop``), wait for the terminal receipt inside a
bounded grace and surface that terminal state (the stream-json terminal ``result``). The owner also
stops a headless session on its own when the socket dies without notice
(``gateway/session_headless.py``).
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from typing import Any

logger = logging.getLogger(__name__)

# One RPC can be slow on a wedged owner: a stop must still reach its bounded exit.
CANCEL_RPC_TIMEOUT_S = 5.0
# How long a stop waits for the interrupted turn's settlement (mirrors gateway_agent's Ctrl-C bound).
STOP_SETTLE_SECONDS = 10.0
_POLL_S = 0.05


def signal_exit_code(signum: int | None) -> int:
    """Conventional shell status for a signal termination (130 SIGINT, 143 SIGTERM, 129 SIGHUP)."""
    return 128 + int(signum or 0)


def rpc_failures():
    """The transport/refusal error family a stop RPC tolerates without masking the signal exit."""
    from websockets.exceptions import WebSocketException
    from hermes_cli.gateway_client import GatewayClientError
    return (GatewayClientError, OSError, TimeoutError, WebSocketException)


class SignalStop:
    """The termination signal a finite run saw, or ``None`` while it may keep running."""

    def __init__(self) -> None:
        self.event = asyncio.Event()
        self.signum: int | None = None

    def set(self, signum: int) -> None:
        if self.signum is None:
            self.signum = signum
        self.event.set()

    @property
    def signalled(self) -> bool:
        return self.signum is not None


class HeadlessSignalScope:
    """Install SIGINT/SIGTERM/SIGHUP handlers for one finite run and restore them on exit.

    The handlers only record the signal and set an event: the finite wait loop then performs the
    gateway cancel, so the stream-json terminal record is still emitted before the process exits.
    """

    _NAMES = ('SIGINT', 'SIGTERM', 'SIGHUP')

    async def __aenter__(self) -> SignalStop:
        self.stop = SignalStop()
        self._loop = asyncio.get_running_loop()
        self._restored: list[tuple[int, Any]] = []
        for name in self._NAMES:
            signum = getattr(signal, name, None)
            if signum is None:
                continue
            try:
                self._loop.add_signal_handler(signum, self.stop.set, signum)  # windows-footgun: ok — wrapped in try/except below
            except (NotImplementedError, RuntimeError, ValueError):
                # Windows Proactor / non-main loop: fall back to the C-level handler.
                with contextlib.suppress(ValueError, OSError, RuntimeError):
                    previous = signal.getsignal(signum)

                    def _handler(received, frame):
                        try:
                            self._loop.call_soon_threadsafe(self.stop.set, received)
                        except RuntimeError:
                            pass  # loop already closing; the default handler restored below stands

                    signal.signal(signum, _handler)
                    self._restored.append((signum, previous))
        return self.stop

    async def __aexit__(self, *exc):
        loop = asyncio.get_running_loop()
        for name in self._NAMES:
            signum = getattr(signal, name, None)
            if signum is None:
                continue
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(signum)
        for signum, previous in self._restored:
            with contextlib.suppress(ValueError, OSError, RuntimeError):
                signal.signal(signum, previous)
        return False


async def _rpc(client, method, timeout, **params):
    return await asyncio.wait_for(client.rpc(method, **params), timeout)


async def cancel_headless_run(client, session_id, admission_id=None, generation=None, *,
                              settle_timeout=STOP_SETTLE_SECONDS):
    """Stop one finite run on the gateway and return its terminal result when it settles.

    Cancel the admission (queued or started), stop the session's background tool processes and
    async delegations, then wait for the terminal receipt inside *settle_timeout*. Every failure
    short of cancellation is tolerated so the CLI still reports the signal exit.
    """
    failures = rpc_failures()
    if admission_id:
        with contextlib.suppress(*failures):
            await _rpc(client, "prompt.cancel", CANCEL_RPC_TIMEOUT_S,
                       session_id=session_id, admission_id=admission_id)
    elif generation is not None:
        with contextlib.suppress(*failures):
            await _rpc(client, "session.interrupt", CANCEL_RPC_TIMEOUT_S,
                       session_id=session_id, execution_generation=generation)
    with contextlib.suppress(*failures):
        await _rpc(client, "process.stop", CANCEL_RPC_TIMEOUT_S, session_id=session_id)
    if not admission_id:
        return {}
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settle_timeout
    last = {}
    while True:
        try:
            receipt = await _rpc(client, "prompt.receipt", CANCEL_RPC_TIMEOUT_S, session_id=session_id,
                                 admission_id=admission_id, include_result=True)
        except failures as exc:
            logger.debug("headless stop receipt unavailable: %s", exc)
            return last
        if isinstance(receipt, dict):
            last = receipt
            if receipt.get("status") == "terminal":
                result = dict(receipt.get("result") or {})
                result.setdefault("interrupted", True)
                result.setdefault("outcome", receipt.get("outcome") or "cancelled")
                result.setdefault("final_response", "")
                return result
        if loop.time() >= deadline:
            return last
        await asyncio.sleep(_POLL_S)
