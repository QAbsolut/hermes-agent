"""Stop a headless (finite, unattended) gateway session when its last viewer dies.

``hermes chat -q`` / ``-Q`` / ``-z`` / ``--format stream-json`` drives a gateway session with no
person reading the terminal. If that process dies without a close (SIGKILL, a crashed wrapper, a
dropped pipe), the ordinary orphan close leaves the turn running for the grace window and keeps
spending tokens (and a long tool keeps running). This is the also-engine-independent stop: cancel
queued finite admissions, hard-interrupt a running finite turn, kill the session's background tool
processes and let the viewer-close path end the row once the interrupted turn settles. Interactive
chats keep the documented detach-and-continue behavior.

A disconnect is classified by the work in flight, never by the session's frozen creation source: a
``chat -q``-created (``oneshot``) session can be resumed interactively, and an interactive session
can host a ``chat -q --resume`` viewer. Only finite admissions are finite-run work; a session with
non-finite (interactive) work pending keeps running when its viewer leaves. A Kanban card attempt
(``kanban_card_v1`` producer marker or a ``kanban`` policy source) is finite but not headless: its
worker socket may drop transiently and redial, so a lost socket is a transport event and the
ordinary orphan-close grace keeps the admission alive.
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress

from gateway.session_contract import SessionActor, SessionRef
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal

ORPHAN_END_REASON = 'ws_orphan_reap'
_STOP_ATTEMPTS = 3


def _finite(row) -> bool:
    payload = getattr(row, 'payload', None)
    return isinstance(payload, Mapping) and bool(payload.get('finite'))


def _kanban_card(row) -> bool:
    """True for a Kanban card attempt: the dispatcher's trusted ``kanban_card_v1`` marker."""
    payload = getattr(row, 'payload', None)
    return isinstance(payload, Mapping) and 'kanban_card_v1' in payload


def _headless_work(row) -> bool:
    """Finite work that belongs to a headless CLI viewer, never a Kanban card attempt."""
    return _finite(row) and not _kanban_card(row)


def _pending_rows(authority, session_id):
    """Blocking: pending (queued/started/unknown) admission rows of *session_id*, or None."""
    try:
        return list(authority_persistence(authority).admissions.list(session_id=session_id))
    except (AuthorityRefusal, KeyError, TypeError):
        return None


def _policy_source(authority, session_id):
    """Blocking: the session's stored policy source, or '' when unreadable."""
    try:
        policy = authority_persistence(authority).bindings.receipt(session_id).policy
    except (AuthorityRefusal, KeyError, TypeError):
        return ''
    return str(policy.get('source') or '') if isinstance(policy, Mapping) else ''


def is_headless_disconnect(authority, session_id):
    """Blocking: *session_id* still has headless (finite, non-card) admission work pending.

    A Kanban card session is never headless even though its admission is finite: a dropped worker
    socket is a transport event, and the ordinary orphan-close grace lets the worker redial and
    resume the same attempt.
    """
    if _policy_source(authority, session_id) == 'kanban':
        return False
    rows = _pending_rows(authority, session_id)
    return bool(rows) and any(_headless_work(row) for row in rows)


def _owner_actor(authority, live):
    source = getattr(live, 'source', None)
    subject = str(getattr(source, 'user_id', '') or '')
    if not subject:
        return None
    return SessionActor(subject, authority.profile_id,
                        frozenset({'session:control', 'session:submit'}), 'headless-stop')


async def _interrupt_generation(authority, actor, ref, generation):
    from gateway.session_managed_worker import interrupt_managed
    if interrupt_managed(authority, actor, ref, generation):
        return
    with suppress(AuthorityRefusal):
        await authority.interrupt(actor, ref, generation)


async def _stop_finite_work(authority, actor, ref):
    """Cancel queued finite admissions and interrupt a finite running turn, bounded and race-safe.

    Non-finite (interactive) admissions are never cancelled or interrupted: the running generation
    is interrupted only when it matches a finite started row, so a finite admission queued behind
    an interactive turn cannot stop that turn.
    """
    interrupted = set()
    for _ in range(_STOP_ATTEMPTS):
        rows = await asyncio.to_thread(_pending_rows, authority, ref.session_id)
        if rows is None:
            return
        queued = [row for row in rows if row.status == 'queued' and _headless_work(row)]
        handle = authority._handle(ref)
        generation = handle.execution_generation
        running_finite = handle.execution_state == 'running' and any(
            row.status == 'started' and row.generation == generation and _headless_work(row) for row in rows)
        if running_finite and generation not in interrupted:
            await _interrupt_generation(authority, actor, ref, generation)
            interrupted.add(generation)
        for row in queued:
            with suppress(AuthorityRefusal):
                await authority.cancel_queued(actor, ref, row.admission_id)
        if not queued and (not running_finite or generation in interrupted):
            return
        await asyncio.sleep(0)


async def stop_disconnected_headless(authority, session_id):
    """Owner-side stop for a headless session whose last viewer vanished.

    Returns whether this handled the disconnect (True: the stop and viewer close are armed;
    False: leave the ordinary orphan-close policy to the caller).
    """
    live = authority.sessions.get(session_id)
    if live is None or live.subscribers:
        return False
    from gateway.session_history_mount import is_history_mount
    if is_history_mount(live):
        return False
    if not await asyncio.to_thread(is_headless_disconnect, authority, session_id):
        return False
    if live.subscribers or authority.sessions.get(session_id) is not live:
        return False  # a viewer re-attached while the policy read ran off the loop
    actor = _owner_actor(authority, live)
    if actor is None:
        return False
    ref = SessionRef(authority.profile_id, session_id)
    try:
        await _stop_finite_work(authority, actor, ref)
        remaining = await asyncio.to_thread(_pending_rows, authority, session_id)
        if remaining is None or any(not _headless_work(row) for row in remaining):
            # No read, or non-headless work (interactive or a Kanban card) is still running/queued:
            # its detach keeps it alive, so leave the session to the ordinary orphan-close policy.
            return False
        if live.subscribers or authority.sessions.get(session_id) is not live:
            return False
        from gateway.session_ancillary import stop_owned_processes
        await stop_owned_processes(authority, ref, source='headless_stop')
        from gateway.session_viewer_close import close_viewer_session
        with suppress(AuthorityRefusal):
            await close_viewer_session(authority, session_id, ORPHAN_END_REASON)
    except AuthorityRefusal:
        return False  # the session retired mid-stop; nothing detached remains to stop
    return True
