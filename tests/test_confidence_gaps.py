"""Tests for confidence_gaps in process_message ui_metadata and MessageResponse."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from api.routes import MessageResponse
from core.discovery_agent import DiscoveryState, process_message
from storage.db import get_db
from storage.models import Base


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tool_response(
    reply: str = "Test reply.",
    asked_followup: bool = True,
    question_type: str = "free_text",
    suggested_answers: list | None = None,
    confidence_gaps: list | None = None,
) -> MagicMock:
    """Build a fake Anthropic API response with a tool_use block."""
    tool_input: dict = {
        "reply": reply,
        "asked_followup_question": asked_followup,
        "question_type": question_type,
        "suggested_answers": suggested_answers or [],
    }
    if confidence_gaps is not None:
        tool_input["confidence_gaps"] = confidence_gaps

    block = MagicMock()
    block.type = "tool_use"
    block.name = "update_discovery_state"
    block.input = tool_input

    response = MagicMock()
    response.content = [block]
    return response


def _make_client(response: MagicMock) -> MagicMock:
    client = MagicMock()
    client.messages.create.return_value = response
    return client


# ---------------------------------------------------------------------------
# process_message() — confidence_gaps in ui_metadata
# ---------------------------------------------------------------------------


class TestProcessMessageConfidenceGaps:
    def test_confidence_gaps_present_in_ui_metadata(self):
        resp = _make_tool_response(confidence_gaps=["salary range not defined"])
        state, reply, ready, meta = process_message(
            conversation_history=[],
            current_state=DiscoveryState(),
            new_message="hello",
            _client=_make_client(resp),
        )
        assert "confidence_gaps" in meta
        assert meta["confidence_gaps"] == ["salary range not defined"]

    def test_confidence_gaps_defaults_to_empty_when_field_absent(self):
        resp = _make_tool_response()  # confidence_gaps not included
        _, _, _, meta = process_message(
            conversation_history=[],
            current_state=DiscoveryState(),
            new_message="hello",
            _client=_make_client(resp),
        )
        assert meta["confidence_gaps"] == []

    def test_confidence_gaps_capped_at_two_items(self):
        resp = _make_tool_response(
            confidence_gaps=["gap one", "gap two", "gap three"]
        )
        _, _, _, meta = process_message(
            conversation_history=[],
            current_state=DiscoveryState(),
            new_message="hello",
            _client=_make_client(resp),
        )
        assert len(meta["confidence_gaps"]) == 2
        assert meta["confidence_gaps"] == ["gap one", "gap two"]

    def test_confidence_gaps_none_coerced_to_empty(self):
        """If Claude returns null for confidence_gaps, treat as []."""
        block = MagicMock()
        block.type = "tool_use"
        block.name = "update_discovery_state"
        block.input = {
            "reply": "Hi",
            "asked_followup_question": True,
            "question_type": "free_text",
            "confidence_gaps": None,
        }
        response = MagicMock()
        response.content = [block]

        _, _, _, meta = process_message(
            conversation_history=[],
            current_state=DiscoveryState(),
            new_message="hello",
            _client=_make_client(response),
        )
        assert meta["confidence_gaps"] == []

    def test_old_mocks_without_confidence_gaps_still_work(self):
        """Backward compatibility: mocks that don't include confidence_gaps return []."""
        block = MagicMock()
        block.type = "tool_use"
        block.name = "update_discovery_state"
        block.input = {
            "reply": "What kind of files?",
            "asked_followup_question": True,
            "question_type": "multiple_choice",
            "suggested_answers": ["PDF", "CSV"],
            # no confidence_gaps key at all
        }
        response = MagicMock()
        response.content = [block]

        _, _, _, meta = process_message(
            conversation_history=[],
            current_state=DiscoveryState(),
            new_message="hello",
            _client=_make_client(response),
        )
        assert meta["confidence_gaps"] == []
        assert meta["suggested_answers"] == ["PDF", "CSV"]


# ---------------------------------------------------------------------------
# MessageResponse schema
# ---------------------------------------------------------------------------


class TestMessageResponseConfidenceGaps:
    def test_message_response_includes_confidence_gaps_field(self):
        resp = MessageResponse(
            reply="Hi",
            conversation_id="abc",
            ready_for_spec=False,
            missing_fields=[],
            confidence_gaps=[],
        )
        assert resp.confidence_gaps == []

    def test_message_response_confidence_gaps_defaults_to_empty(self):
        resp = MessageResponse(
            reply="Hi",
            conversation_id="abc",
            ready_for_spec=False,
            missing_fields=[],
        )
        assert resp.confidence_gaps == []

    def test_message_response_confidence_gaps_populated(self):
        resp = MessageResponse(
            reply="What salary range?",
            conversation_id="abc",
            ready_for_spec=False,
            missing_fields=[],
            confidence_gaps=["salary range not defined"],
        )
        assert resp.confidence_gaps == ["salary range not defined"]


# ---------------------------------------------------------------------------
# API integration
# ---------------------------------------------------------------------------


@pytest.fixture()
def _test_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    yield session
    session.close()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def _client(_test_db):
    def override():
        try:
            yield _test_db
        finally:
            pass

    app.dependency_overrides[get_db] = override
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _stub_process_message(state, reply, ready, gaps):
    def _impl(*args, **kwargs):
        return state, reply, ready, {
            "question_type": "free_text",
            "suggested_answers": [],
            "confidence_gaps": gaps,
        }
    return _impl


class TestSendMessageConfidenceGapsApi:
    def test_confidence_gaps_empty_in_response_when_not_returned(
        self, _client, _test_db
    ):
        proj = _client.post("/api/v1/projects", json={"name": "P"}).json()

        with patch(
            "api.routes.process_message",
            side_effect=_stub_process_message(DiscoveryState(), "Next?", False, []),
        ):
            resp = _client.post(
                f"/api/v1/projects/{proj['id']}/messages",
                json={"message": "hello", "uploaded_files": []},
            )

        assert resp.status_code == 200
        assert resp.json()["confidence_gaps"] == []

    def test_confidence_gaps_forwarded_from_ui_metadata(self, _client, _test_db):
        proj = _client.post("/api/v1/projects", json={"name": "P"}).json()

        with patch(
            "api.routes.process_message",
            side_effect=_stub_process_message(
                DiscoveryState(), "What salary?", False,
                ["salary range not defined"],
            ),
        ):
            resp = _client.post(
                f"/api/v1/projects/{proj['id']}/messages",
                json={"message": "hello", "uploaded_files": []},
            )

        assert resp.status_code == 200
        assert resp.json()["confidence_gaps"] == ["salary range not defined"]
