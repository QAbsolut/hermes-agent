"""``session.active_list`` on the session authority: the live state of the turns it owns.

Desktop's silent-turn check (``session-states.ts`` ``onEventSilence``) and its sidebar poll read
this verb. Unregistered here, the WS fell back to the legacy sidecar's handler, which lists only
the sidecar's own ``_sessions`` and never an authority-owned session: a foreground tool quiet for
45 s read as a reaped turn, and Desktop painted "Hermes ended this turn without a reply" over a
turn that was still running. Rows keep ``server._session_live_item``'s shape; ``id`` and
``session_key`` are both the session id, as ``session.resume`` reports them.
"""
from __future__ import annotations

import asyncio

from persistence.core.errors import AuthorityRefusal


def _record_unread(rec) -> bool:
    """The store's unread watermark rule, read off a contract ``SessionRecord``: unread when
    activity postdates ``last_read_at`` (NULL = never tracked = read). The live listing's row
    carries no watermark, so the record is fetched per session through the contract ``get``."""
    last_read = getattr(rec, 'last_read_at', None)
    if last_read is None:
        return False
    last_active = getattr(rec, 'last_active', None) or getattr(rec, 'started_at', None)
    return float(last_active or 0) > float(last_read)


def _status(live, handle, pending) -> str:
    if handle.execution_state == 'running':
        from gateway.session_server_requests import open_requests
        sid = handle.ref.session_id
        # A question holds the turn: a shared control (approval) or a viewer request (clarify batch,
        # sudo, secret, vault) still open on the stream. Read-only: a poll must not prune (``snapshot``
        # with this listing's generation would settle a successor turn's prompts, and it is the viewer's).
        asked = live.controls.waiting_kinds() or open_requests(live.event_stream, sid)
        return 'waiting' if asked else 'working'
    # Admitted, not yet claimed by the drain: the turn exists, its agent has not started.
    return 'starting' if any(row['status'] == 'queued' for row in pending) else 'idle'


def _statuses(entries) -> list[str]:
    """Worker thread: a running turn's status takes its stream lock and the approval and viewer-request
    locks, which the turn's own thread holds while it asks."""
    return [_status(entry.live, entry.handle, entry.pending) for entry in entries]


async def active_list(connection, ref, params):
    if set(params) - {'profile', 'current_session_id'}:
        raise AuthorityRefusal('invalid_params')
    if 'session:read' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    from gateway.session_live_listing import live_entries, running_turn_started_at
    from gateway.session_persistence import authority_persistence
    from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES
    authority = connection.authority
    current = str(params.get('current_session_id') or '')
    # The same population as the live ``session.list`` feed, hidden chats included: a hidden chat open
    # in a pane still needs its turn's liveness.
    entries = [entry for entry in await live_entries(authority, connection.actor)
               if entry.row.get('source') not in INTERNAL_LISTING_SOURCES and not entry.closed]
    if not entries:
        return {'sessions': []}
    statuses = await asyncio.to_thread(_statuses, entries)
    if authority.retiring or authority.retired:
        return {'sessions': []}  # parked or unserved during the read, as ``live_entries`` answers
    # The live listing's row carries no read watermark or workspace identity; the contract's
    # ``sessions.get`` does, one small read per live session, off the loop like every other store read.
    store = authority_persistence(authority)
    records = await asyncio.to_thread(lambda: [store.sessions.get(entry.session_id) for entry in entries])
    rows = []
    for entry, status, rec in zip(entries, statuses, records):
        if authority.sessions.get(entry.session_id) is not entry.live:
            continue  # retired or restored anew during the read, as ``live_entries`` drops one
        row = entry.row
        sid, started = entry.session_id, float(row.get('started_at') or 0)
        # Additive dashboard fields (Overwatch's session-status dot), matching the legacy sidecar
        # item's shape: `unread` off the same row this loop already fetched, workspace identity the
        # way projects.tree carries it, and live delegations from the registry.
        try:
            # `tools/async_delegation` was deleted upstream (moved into the agent package); the
            # registry now lives at agent/subagents/background.py. Importing the dead path raised
            # ModuleNotFoundError on EVERY row, and the except below turned that into
            # has_active_delegations=True for every session — a permanent bug wearing the costume
            # of the correct "don't claim idle" fallback.
            from agent.subagents.background import has_live_for_session
            delegations = has_live_for_session(session_key=sid, origin_ui_session_id=sid)
        except Exception:  # health: allow BLE001 -- a transient registry failure must read as busy background work, never as idle
            delegations = True  # a transient registry failure must not read as idle background work
        rows.append({'current': sid == current, 'id': sid, 'session_key': sid,
                     'last_active': float(row.get('ended_at') or started), 'started_at': started,
                     'message_count': int(row.get('message_count') or 0),
                     'model': str(row.get('model') or ''), 'preview': '', 'title': row.get('title') or '',
                     'source': row.get('source'), 'status': status,
                     'turn_started_at': running_turn_started_at(entry.pending),
                     'has_active_delegations': delegations,
                     'unread': bool(_record_unread(rec)),
                     'cwd': getattr(rec, 'cwd', None), 'git_branch': getattr(rec, 'git_branch', None),
                     'git_repo_root': getattr(rec, 'git_repo_root', None)})
    return {'sessions': rows}
