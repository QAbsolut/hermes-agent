"""``hermes sessions stop``: stop a live gateway session's turn and tool processes, and report it.

This is the explicit stop path for a session whose CLI viewer may already be gone (a killed
``chat -q --format stream-json`` run, a crashed wrapper, or an operator stopping someone else's
run). It cancels every queued/running admission on the gateway, kills the session's background tool
processes and async delegations, waits a bounded grace for settlement, and prints each admission's
terminal state. Interactive sessions stay open afterwards.
"""
from __future__ import annotations

import asyncio
import sys

from hermes_cli.headless_stop import CANCEL_RPC_TIMEOUT_S as _STOP_RPC_TIMEOUT_S
from hermes_cli.headless_stop import STOP_SETTLE_SECONDS as _STOP_SETTLE_SECONDS

_POLL_S = 0.05


async def _resume(client, name):
    """Exact session id first, then title, as ``hermes chat --resume`` / ``-c`` resolve it."""
    from hermes_cli.gateway_client import GatewayClientError
    for key in ("session_id", "title"):
        try:
            return await client.rpc("session.resume", **{key: name})
        except GatewayClientError as exc:
            if str(exc) != "not_found":
                raise
    raise GatewayClientError(f"No session found matching '{name}'. Use 'hermes sessions list' to see available sessions.")


async def _rpc(client, method, **params):
    return await asyncio.wait_for(client.rpc(method, **params), _STOP_RPC_TIMEOUT_S)


async def _settle(client, session_id, rows):
    """Wait for each stopped admission to reach a terminal receipt, then return the receipts."""
    from hermes_cli.headless_stop import rpc_failures
    failures = rpc_failures()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _STOP_SETTLE_SECONDS
    pending = {row["admission_id"] for row in rows}
    receipts = {}
    while pending:
        for admission_id in list(pending):
            try:
                receipt = await _rpc(client, "prompt.receipt", session_id=session_id,
                                     admission_id=admission_id, include_result=True)
            except failures:  # transport failure is reported as an unsettled admission below
                receipt = None
            if isinstance(receipt, dict):
                receipts[admission_id] = receipt
                if receipt.get("status") == "terminal":
                    pending.discard(admission_id)
        if not pending or loop.time() >= deadline:
            break
        await asyncio.sleep(_POLL_S)
    return [receipts.get(row["admission_id"]) or {"admission_id": row["admission_id"], "status": row.get("status")}
            for row in rows]


async def _stop_session(args):
    from hermes_cli.gateway_client import GatewayClientError, connect_gateway
    from hermes_cli.headless_stop import rpc_failures
    failures = rpc_failures()
    async with connect_gateway() as client:
        snapshot = await _resume(client, args.session)
        session_id = snapshot.get("session_id") or snapshot["stored_session_id"]
        pending = list(snapshot.get("pending") or [])
        running = bool(snapshot.get("running"))
        generation = snapshot.get("execution_generation")
        work = [row for row in pending if row.get("status") in ("queued", "started")]
        if not work and not running:
            stopped = {}
            try:
                stopped = await _rpc(client, "process.stop", session_id=session_id)
            except failures as exc:
                print(f"Could not stop background processes: {exc}", file=sys.stderr)
            killed = int(stopped.get("killed", 0)) if isinstance(stopped, dict) else 0
            print(f"No running turn on session {session_id}."
                  + (f" Stopped {killed} background process(es)." if killed else ""))
            return 0
        for row in work:
            try:
                await _rpc(client, "prompt.cancel", session_id=session_id,
                           admission_id=row["admission_id"])
            except GatewayClientError as exc:
                if str(exc) != "not_found":
                    print(f"Could not cancel {row['admission_id']}: {exc}", file=sys.stderr)
            except failures as exc:
                print(f"Could not cancel {row['admission_id']}: {exc}", file=sys.stderr)
        if running and not any(row.get("status") == "started" for row in work) and generation is not None:
            try:
                await _rpc(client, "session.interrupt", session_id=session_id,
                           execution_generation=generation)
            except failures as exc:
                print(f"Could not interrupt the running turn: {exc}", file=sys.stderr)
        stopped_processes = {}
        try:
            stopped_processes = await _rpc(client, "process.stop", session_id=session_id)
        except failures as exc:
            print(f"Could not stop background processes: {exc}", file=sys.stderr)
        receipts = await _settle(client, session_id, work)
        for receipt in receipts:
            state = receipt.get("status") or "unknown"
            outcome = receipt.get("outcome") or "-"
            print(f"Stopped {receipt.get('admission_id')}: {state} (outcome: {outcome})")
        killed = int(stopped_processes.get("killed", 0)) if isinstance(stopped_processes, dict) else 0
        if killed:
            print(f"Stopped {killed} background process(es).")
        return 0 if receipts and all(r.get("status") == "terminal" for r in receipts) else 1


def add_stop_parser(sessions_subparsers) -> None:
    parser = sessions_subparsers.add_parser(
        "stop", help="Cancel a session's running or queued turn and kill its tool subprocesses",
        description="Cancel the session's queued/running gateway turn, stop its background tool "
            "processes and async delegations, and report each admission's terminal state. Use this "
            "when a headless `hermes chat -q --format stream-json` run had to be killed, or to stop "
            "a live run from another terminal. Interactive chats stay open afterwards; only the "
            "work stops.")
    parser.add_argument("session", help="Session ID or title")


def cmd_stop(args) -> int:
    from websockets.exceptions import WebSocketException
    from hermes_cli.gateway_client import GatewayClientError
    try:
        return asyncio.run(_stop_session(args))
    except (GatewayClientError, OSError, TimeoutError, WebSocketException) as exc:
        message = str(exc) if isinstance(exc, GatewayClientError) else "Gateway connection/read failed"
        print("Error: " + message, file=sys.stderr)
        return 1
