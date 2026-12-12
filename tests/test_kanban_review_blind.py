"""Reviewer runs must not be handed the implementer's own account.

Rationale: a reviewer claimed from the review column reads the prior run's
``summary`` — the author describing their own work — before ever seeing the
diff. That is the sympathy bias review exists to remove. The blinding keeps
outcome, error and metadata (facts about the work) and withholds only prose
(the author's framing).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect

PROSE = "IMPLEMENTER-PROSE: refactored everything, every test passes, trust me."
META = {"changed_files": ["hermes_cli/example.py"], "tests_run": 12}


@pytest.fixture()
def board(tmp_path: Path):
    conn = connect(tmp_path / "kanban.db")
    yield conn
    conn.close()


def _implement_and_request_review(conn) -> str:
    tid = kb.create_task(conn, title="blind-context probe", body="do the thing",
                         assignee="tester")
    kb.claim_task(conn, tid, claimer="impl")
    kb.request_review(conn, tid, summary=PROSE, metadata=META)
    return tid


def test_reviewer_context_withholds_implementer_prose(board):
    tid = _implement_and_request_review(board)
    assert kb.claim_review_task(board, tid, claimer="rev") is not None

    ctx = kb.build_worker_context(board, tid)

    assert PROSE not in ctx, "implementer's own account leaked into the review context"
    assert "example.py" in ctx, "factual metadata must survive blinding"
    assert "withheld" in ctx.lower(), "the reviewer must be told why the account is missing"


def test_implementer_retry_still_sees_prior_prose(board):
    """Blinding is scoped to reviewer runs; a retrying implementer keeps it."""
    tid = kb.create_task(board, title="control probe", body="x", assignee="tester")
    kb.claim_task(board, tid, claimer="impl")
    kb.request_review(board, tid, summary=PROSE, metadata=META)
    # push it back to ready as a changes-requested retry, then re-claim
    kb.request_changes(board, tid, reason="needs work")
    kb.claim_task(board, tid, claimer="impl2")

    ctx = kb.build_worker_context(board, tid)
    assert PROSE in ctx
