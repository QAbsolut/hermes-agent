"""Contract: which session sources are hidden from the human pickers.

The list is a tuple of constants duplicated in two places (the conversation facade and the
sqlite store). If either copy drifts, pickers silently start showing machine rows again —
or, worse, start hiding something the user needs. Nothing previously asserted the intent,
so a refactor could undo it with a green suite.

Decisions encoded here (2026-12-07):
  * ``subagent`` IS hidden — delegate_task children are machinery, and 26 of them were
    appearing in the pickers as if they were conversations the user had. Their transcripts
    stay reachable through the delegation tree, and hiding is presentation-only:
    ``session_search`` still finds them.
  * ``cron`` is deliberately NOT hidden — a scheduled run's conversation is something the
    user may genuinely want to open and read.
"""

from __future__ import annotations

import inspect

import persistence.conversation.sessions as facade
import persistence.sqlite.conversation._store.sessions as store


def test_subagent_children_are_hidden_from_human_pickers():
    assert "subagent" in facade.INTERNAL_LISTING_SOURCES


def test_cron_sessions_stay_visible():
    # Deliberate: cron conversations are real work the user may want to open.
    assert "cron" not in facade.INTERNAL_LISTING_SOURCES


def test_both_copies_of_the_constant_agree():
    assert facade.INTERNAL_LISTING_SOURCES == store.INTERNAL_LISTING_SOURCES


def test_unrelated_sources_are_not_hidden():
    for source in ("desktop", "cli", "local", "discord"):
        assert source not in facade.INTERNAL_LISTING_SOURCES, source


def test_gateway_exclusions_add_api_server_without_mutating_the_constant():
    from gateway.session_listing import _excluded_sources

    excluded = _excluded_sources()
    assert "api_server" in excluded
    assert set(facade.INTERNAL_LISTING_SOURCES).issubset(set(excluded))
    # The helper must build a new tuple, never append in place to the shared constant.
    assert isinstance(excluded, tuple)
    assert "api_server" not in facade.INTERNAL_LISTING_SOURCES


def test_constant_is_an_immutable_tuple():
    # A list here would let any caller mutate the picker contract at runtime.
    assert isinstance(facade.INTERNAL_LISTING_SOURCES, tuple)
    assert isinstance(store.INTERNAL_LISTING_SOURCES, tuple)
    assert inspect.ismodule(facade) and inspect.ismodule(store)
