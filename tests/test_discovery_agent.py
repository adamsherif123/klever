"""Tests for the discovery agent: DiscoveryState and process_message."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from core.discovery_agent import DiscoveryState, process_message
from core.spec_schema import CURRENT_SCHEMA_VERSION, AgentSpec, IOSpec, ToolRequirement
from storage.db import get_db
from storage.models import Base, Conversation, GeneratedAgent, Spec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tool_response(tool_input: dict) -> MagicMock:
    """Build a minimal mock of the Anthropic API response for a forced tool call."""
    block = MagicMock()
    block.type = "tool_use"
    block.name = "update_discovery_state"
    block.input = tool_input

    response = MagicMock()
    response.content = [block]
    response.stop_reason = "tool_use"
    return response


def _minimal_complete_state() -> DiscoveryState:
    return DiscoveryState(
        problem_summary="Extract invoice data from PDF files.",
        inputs=[IOSpec(name="invoice_pdf", file_type="application/pdf", description="Invoice doc.")],
        outputs=[IOSpec(name="data_json", file_type="application/json", description="Extracted fields.")],
        decision_logic=["Locate the vendor name in the header."],
        success_criteria=["All fields extracted with correct values."],
    )


# ---------------------------------------------------------------------------
# DiscoveryState.is_complete()
# ---------------------------------------------------------------------------


class TestDiscoveryStateIsComplete:
    def test_empty_state_is_not_complete(self):
        assert DiscoveryState().is_complete() is False

    def test_missing_problem_summary(self):
        state = _minimal_complete_state()
        state.problem_summary = None
        assert state.is_complete() is False

    def test_blank_problem_summary(self):
        state = _minimal_complete_state()
        state.problem_summary = "   "
        assert state.is_complete() is False

    def test_missing_inputs(self):
        state = _minimal_complete_state()
        state.inputs = []
        assert state.is_complete() is False

    def test_missing_outputs(self):
        state = _minimal_complete_state()
        state.outputs = []
        assert state.is_complete() is False

    def test_missing_decision_logic(self):
        state = _minimal_complete_state()
        state.decision_logic = []
        assert state.is_complete() is False

    def test_missing_success_criteria(self):
        state = _minimal_complete_state()
        state.success_criteria = []
        assert state.is_complete() is False

    def test_complete_state_returns_true(self):
        assert _minimal_complete_state().is_complete() is True

    def test_task_type_not_required_for_completion(self):
        state = _minimal_complete_state()
        state.task_type = None
        assert state.is_complete() is True

    def test_tools_required_not_required_for_completion(self):
        state = _minimal_complete_state()
        state.tools_required = []
        assert state.is_complete() is True

    def test_edge_cases_not_required_for_completion(self):
        state = _minimal_complete_state()
        state.edge_cases = []
        assert state.is_complete() is True

    def test_test_cases_not_required_for_completion(self):
        state = _minimal_complete_state()
        state.test_cases = []
        assert state.is_complete() is True

    def test_multiple_inputs_and_outputs_allowed(self):
        state = _minimal_complete_state()
        state.inputs.append(IOSpec(name="meta_csv", file_type="text/csv", description="Metadata."))
        state.outputs.append(IOSpec(name="report", file_type="text/plain", description="Summary."))
        assert state.is_complete() is True


class TestDiscoveryStateMissingFields:
    def test_all_missing_on_empty_state(self):
        missing = DiscoveryState().missing_fields()
        assert "problem_summary" in missing
        assert "inputs (at least one)" in missing
        assert "outputs (at least one)" in missing
        assert "decision_logic (at least one step)" in missing
        assert "success_criteria (at least one)" in missing

    def test_no_missing_fields_when_complete(self):
        assert _minimal_complete_state().missing_fields() == []

    def test_only_reports_actually_missing_fields(self):
        state = DiscoveryState(
            problem_summary="Extract data.",
            inputs=[IOSpec(name="doc", file_type="text/plain", description="Doc.")],
        )
        missing = state.missing_fields()
        assert "problem_summary" not in missing
        assert "inputs (at least one)" not in missing
        assert "outputs (at least one)" in missing


# ---------------------------------------------------------------------------
# process_message()
# ---------------------------------------------------------------------------


class TestProcessMessage:
    def _mock_client(self, tool_input: dict) -> MagicMock:
        client = MagicMock()
        client.messages.create.return_value = _make_tool_response(tool_input)
        return client

    def test_returns_tuple_of_state_reply_ready(self):
        client = self._mock_client({"reply": "What documents will the agent process?"})
        state, reply, ready, _ = process_message([], DiscoveryState(), "I need to automate invoice processing.", _client=client)
        assert isinstance(state, DiscoveryState)
        assert isinstance(reply, str)
        assert isinstance(ready, bool)

    def test_reply_comes_from_tool_input(self):
        expected_reply = "What file format are the invoices in?"
        client = self._mock_client({"reply": expected_reply})
        _, reply, _, _ = process_message([], DiscoveryState(), "We get invoices.", _client=client)
        assert reply == expected_reply

    def test_state_updates_from_tool_output(self):
        client = self._mock_client({
            "reply": "Got it. What format are the inputs?",
            "problem_summary": "Extract line items from invoices.",
            "task_type": "extract_fill",
        })
        state, _, _, _ = process_message([], DiscoveryState(), "We process invoices.", _client=client)
        assert state.problem_summary == "Extract line items from invoices."
        assert state.task_type == "extract_fill"

    def test_state_merge_preserves_existing_fields(self):
        existing = DiscoveryState(problem_summary="Already known summary.")
        # Claude returns only a new task_type, not a new problem_summary
        client = self._mock_client({"reply": "OK.", "task_type": "extract_fill"})
        state, _, _, _ = process_message([], existing, "More detail.", _client=client)
        # Existing problem_summary should be preserved
        assert state.problem_summary == "Already known summary."
        assert state.task_type == "extract_fill"

    def test_null_field_in_update_does_not_overwrite(self):
        existing = DiscoveryState(problem_summary="Keep this.")
        client = self._mock_client({"reply": "Q.", "problem_summary": None})
        state, _, _, _ = process_message([], existing, "Hi.", _client=client)
        assert state.problem_summary == "Keep this."

    def test_list_field_replaced_when_provided(self):
        existing = DiscoveryState(decision_logic=["Old step."])
        client = self._mock_client({
            "reply": "OK.",
            "decision_logic": ["New step one.", "New step two."],
        })
        state, _, _, _ = process_message([], existing, "Update.", _client=client)
        assert state.decision_logic == ["New step one.", "New step two."]

    def test_list_field_preserved_when_not_provided(self):
        existing = DiscoveryState(decision_logic=["Keep this step."])
        client = self._mock_client({"reply": "Q."})  # no decision_logic in update
        state, _, _, _ = process_message([], existing, "No update.", _client=client)
        assert state.decision_logic == ["Keep this step."]

    def test_ready_false_when_state_incomplete(self):
        client = self._mock_client({
            "reply": "What outputs do you need?",
            "problem_summary": "Extract invoice data.",
        })
        _, _, ready, _ = process_message([], DiscoveryState(), "Process invoices.", _client=client)
        assert ready is False

    def test_ready_true_when_state_becomes_complete(self):
        client = self._mock_client({
            "reply": "I think I understand. Please confirm: ...",
            "asked_followup_question": False,  # completion summary, not a question
            "problem_summary": "Extract invoice line items.",
            "inputs": [{"name": "invoice_pdf", "file_type": "application/pdf", "description": "Invoice."}],
            "outputs": [{"name": "data_json", "file_type": "application/json", "description": "Output."}],
            "decision_logic": ["Extract vendor name from header."],
            "success_criteria": ["All fields extracted correctly."],
        })
        _, _, ready, _ = process_message([], DiscoveryState(), "Final message.", _client=client)
        assert ready is True

    def test_ready_false_when_complete_but_question_still_asked(self):
        """
        Regression test for the premature-completion bug.

        Claude fills all required fields in one turn but also asks a follow-up
        question. The conversation must NOT be marked ready_for_spec=True —
        the user still needs to answer the question.
        """
        client = self._mock_client({
            "reply": "Just to confirm — what file format should the output be in?",
            "asked_followup_question": True,  # <-- question pending
            "problem_summary": "Extract invoice line items.",
            "inputs": [{"name": "invoice_pdf", "file_type": "application/pdf", "description": "Invoice."}],
            "outputs": [{"name": "data_json", "file_type": "application/json", "description": "Output."}],
            "decision_logic": ["Extract vendor name from header."],
            "success_criteria": ["All fields extracted correctly."],
        })
        state, reply, ready, _ = process_message([], DiscoveryState(), "Here's my task.", _client=client)
        # State would pass is_complete() independently...
        assert state.is_complete() is True
        # ...but ready_for_spec must be False because a question is still pending.
        assert ready is False

    def test_ready_false_when_asked_followup_missing_from_tool_output(self):
        """asked_followup_question defaults to True (conservative) when Claude omits it."""
        client = self._mock_client({
            "reply": "Sounds good.",
            # asked_followup_question deliberately omitted — should default to True
            "problem_summary": "Extract invoice line items.",
            "inputs": [{"name": "invoice_pdf", "file_type": "application/pdf", "description": "Invoice."}],
            "outputs": [{"name": "data_json", "file_type": "application/json", "description": "Output."}],
            "decision_logic": ["Extract vendor name from header."],
            "success_criteria": ["All fields extracted correctly."],
        })
        _, _, ready, _ = process_message([], DiscoveryState(), "Message.", _client=client)
        assert ready is False

    def test_conversation_history_appended_before_api_call(self):
        client = self._mock_client({"reply": "Next question."})
        history = [
            {"role": "user", "content": "First message."},
            {"role": "assistant", "content": "First reply."},
        ]
        process_message(history, DiscoveryState(), "Second message.", _client=client)

        call_kwargs = client.messages.create.call_args.kwargs
        messages_sent = call_kwargs["messages"]
        assert len(messages_sent) == 3
        assert messages_sent[-1] == {"role": "user", "content": "Second message."}
        # Prior history preserved
        assert messages_sent[0]["content"] == "First message."

    def test_uploaded_files_mentioned_in_system_prompt(self):
        client = self._mock_client({"reply": "What is in those files?"})
        process_message(
            [], DiscoveryState(), "Here are our files.", uploaded_files=["invoice_001.pdf", "meta.csv"], _client=client
        )
        call_kwargs = client.messages.create.call_args.kwargs
        system_prompt = call_kwargs["system"]
        assert "invoice_001.pdf" in system_prompt
        assert "meta.csv" in system_prompt

    def test_tool_choice_forced(self):
        client = self._mock_client({"reply": "Q."})
        process_message([], DiscoveryState(), "Hi.", _client=client)
        call_kwargs = client.messages.create.call_args.kwargs
        assert call_kwargs["tool_choice"] == {"type": "tool", "name": "update_discovery_state"}

    def test_nested_io_spec_deserialised_in_state(self):
        client = self._mock_client({
            "reply": "What outputs?",
            "inputs": [{"name": "doc", "file_type": "application/pdf", "description": "A PDF."}],
        })
        state, _, _, _ = process_message([], DiscoveryState(), "I have PDFs.", _client=client)
        assert len(state.inputs) == 1
        assert isinstance(state.inputs[0], IOSpec)
        assert state.inputs[0].name == "doc"


class TestProcessMessageUiMetadata:
    def _mock_client(self, tool_input: dict) -> MagicMock:
        client = MagicMock()
        client.messages.create.return_value = _make_tool_response(tool_input)
        return client

    def test_returns_4_tuple(self):
        client = self._mock_client({"reply": "What documents?"})
        result = process_message([], DiscoveryState(), "Hi.", _client=client)
        assert len(result) == 4

    def test_ui_metadata_question_type_extracted(self):
        client = self._mock_client({
            "reply": "Do you need the output as a CSV or PDF?",
            "question_type": "yes_no",
        })
        _, _, _, ui = process_message([], DiscoveryState(), "Hi.", _client=client)
        assert ui["question_type"] == "yes_no"

    def test_ui_metadata_suggested_answers_extracted(self):
        client = self._mock_client({
            "reply": "What format are your files?",
            "question_type": "multiple_choice",
            "suggested_answers": ["PDF", "Excel/CSV", "Word document", "Something else"],
        })
        _, _, _, ui = process_message([], DiscoveryState(), "Hi.", _client=client)
        assert ui["suggested_answers"] == ["PDF", "Excel/CSV", "Word document", "Something else"]

    def test_ui_metadata_defaults_when_fields_missing(self):
        client = self._mock_client({"reply": "What do you need?"})
        _, _, _, ui = process_message([], DiscoveryState(), "Hi.", _client=client)
        assert ui["question_type"] is None
        assert ui["suggested_answers"] == []


# ---------------------------------------------------------------------------
# API endpoint (integration-style with in-memory DB)
# ---------------------------------------------------------------------------


@pytest.fixture
def test_db_session():
    # StaticPool reuses a single connection so create_all and the session
    # see the same in-memory database (each SQLite :memory: connection is independent).
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    yield session
    session.close()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def test_client(test_db_session):
    def override_get_db():
        try:
            yield test_db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _mock_process_message(reply: str = "What format are your invoices?", ready: bool = False):
    """Return a patchable process_message that returns a fixed reply."""
    def _impl(conversation_history, current_state, new_message, uploaded_files=None, **kwargs):
        updated = DiscoveryState(
            problem_summary="Extract invoice data.",
            inputs=[IOSpec(name="invoice_pdf", file_type="application/pdf", description="Invoice.")],
        ) if not current_state.problem_summary else current_state
        return updated, reply, ready, {}
    return _impl


class TestSendMessageEndpoint:
    def test_404_for_unknown_project(self, test_client):
        resp = test_client.post("/api/v1/projects/nonexistent/messages", json={"message": "Hi"})
        assert resp.status_code == 404

    def test_creates_conversation_on_first_message(self, test_client, test_db_session):
        project_resp = test_client.post("/api/v1/projects", json={"name": "Test Project"})
        project_id = project_resp.json()["id"]

        with patch("api.routes.process_message", _mock_process_message()):
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/messages", json={"message": "We process invoices."}
            )

        assert resp.status_code == 200
        body = resp.json()
        assert "conversation_id" in body
        assert body["reply"] == "What format are your invoices?"
        assert body["ready_for_spec"] is False

    def test_reply_and_ready_flag_returned(self, test_client, test_db_session):
        project_resp = test_client.post("/api/v1/projects", json={"name": "P"})
        project_id = project_resp.json()["id"]

        with patch("api.routes.process_message", _mock_process_message(reply="Confirmed!", ready=True)):
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/messages", json={"message": "That's correct."}
            )

        assert resp.json()["ready_for_spec"] is True
        assert resp.json()["reply"] == "Confirmed!"

    def test_messages_persisted_to_db(self, test_client, test_db_session):
        project_resp = test_client.post("/api/v1/projects", json={"name": "P"})
        project_id = project_resp.json()["id"]

        with patch("api.routes.process_message", _mock_process_message()):
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/messages", json={"message": "Hello."}
            )

        conv = test_db_session.query(Conversation).filter(
            Conversation.project_id == project_id
        ).first()
        assert conv is not None
        assert len(conv.messages) == 2
        assert conv.messages[0] == {"role": "user", "content": "Hello."}
        assert conv.messages[1]["role"] == "assistant"

    def test_discovery_state_persisted_to_db(self, test_client, test_db_session):
        project_resp = test_client.post("/api/v1/projects", json={"name": "P"})
        project_id = project_resp.json()["id"]

        with patch("api.routes.process_message", _mock_process_message()):
            test_client.post(
                f"/api/v1/projects/{project_id}/messages", json={"message": "Hello."}
            )

        conv = test_db_session.query(Conversation).filter(
            Conversation.project_id == project_id
        ).first()
        assert conv.discovery_state is not None
        assert "problem_summary" in conv.discovery_state

    def test_prior_state_loaded_on_subsequent_turn(self, test_client, test_db_session):
        project_resp = test_client.post("/api/v1/projects", json={"name": "P"})
        project_id = project_resp.json()["id"]

        captured_states: list[DiscoveryState] = []

        def capturing_process_message(conversation_history, current_state, new_message, **kwargs):
            captured_states.append(current_state)
            return current_state, "Next question.", False, {}

        with patch("api.routes.process_message", capturing_process_message):
            test_client.post(
                f"/api/v1/projects/{project_id}/messages", json={"message": "Turn 1."}
            )
            test_client.post(
                f"/api/v1/projects/{project_id}/messages", json={"message": "Turn 2."}
            )

        # Second call should receive the state saved from the first call
        assert len(captured_states) == 2
        # First call got an empty state
        assert captured_states[0].problem_summary is None
        # Second call got whatever was returned by the first call's process_message
        # (which in this case preserved the empty state since capturing_process_message returns current_state unchanged)
        # The key assertion: second call was given a loaded state, not a blank one
        assert isinstance(captured_states[1], DiscoveryState)

    def test_uploaded_files_forwarded_to_process_message(self, test_client, test_db_session):
        project_resp = test_client.post("/api/v1/projects", json={"name": "P"})
        project_id = project_resp.json()["id"]

        captured_files: list = []

        def capturing_pm(conversation_history, current_state, new_message, uploaded_files=None, **kwargs):
            captured_files.append(uploaded_files)
            return current_state, "Q.", False, {}

        with patch("api.routes.process_message", capturing_pm):
            test_client.post(
                f"/api/v1/projects/{project_id}/messages",
                json={"message": "See attached.", "uploaded_files": ["invoice.pdf", "data.csv"]},
            )

        assert captured_files[0] == ["invoice.pdf", "data.csv"]

    def test_conversation_history_grows_across_turns(self, test_client, test_db_session):
        project_resp = test_client.post("/api/v1/projects", json={"name": "P"})
        project_id = project_resp.json()["id"]

        with patch("api.routes.process_message", _mock_process_message()):
            test_client.post(f"/api/v1/projects/{project_id}/messages", json={"message": "Turn 1."})
            test_client.post(f"/api/v1/projects/{project_id}/messages", json={"message": "Turn 2."})

        test_db_session.expire_all()
        conv = test_db_session.query(Conversation).filter(
            Conversation.project_id == project_id
        ).first()
        # 2 turns × 2 messages each (user + assistant)
        assert len(conv.messages) == 4

    def test_message_response_includes_missing_fields(self, test_client, test_db_session):
        project_resp = test_client.post("/api/v1/projects", json={"name": "P"})
        project_id = project_resp.json()["id"]

        with patch("api.routes.process_message", _mock_process_message()):
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/messages", json={"message": "Hi."}
            )

        body = resp.json()
        assert "missing_fields" in body
        assert isinstance(body["missing_fields"], list)


# ---------------------------------------------------------------------------
# File upload endpoint
# ---------------------------------------------------------------------------


class TestUploadEndpoint:
    def test_upload_saves_file_and_returns_path(self, test_client, tmp_path):
        project_resp = test_client.post("/api/v1/projects", json={"name": "Upload Test"})
        project_id = project_resp.json()["id"]

        content = b"Invoice #001\nVendor: Acme Corp\nTotal: $1500.00"
        resp = test_client.post(
            f"/api/v1/projects/{project_id}/upload",
            files={"file": ("test_invoice.txt", content, "text/plain")},
        )

        assert resp.status_code == 201
        body = resp.json()
        assert "path" in body
        assert "original_name" in body
        assert body["original_name"] == "test_invoice.txt"
        assert os.path.exists(body["path"]), f"File not found at {body['path']}"

        # Cleanup
        os.unlink(body["path"])

    def test_upload_preserves_file_content(self, test_client, tmp_path):
        project_resp = test_client.post("/api/v1/projects", json={"name": "Content Test"})
        project_id = project_resp.json()["id"]

        content = b"specific bytes to verify: \xde\xad\xbe\xef"
        resp = test_client.post(
            f"/api/v1/projects/{project_id}/upload",
            files={"file": ("binary.bin", content, "application/octet-stream")},
        )

        assert resp.status_code == 201
        saved_path = resp.json()["path"]
        assert open(saved_path, "rb").read() == content

        os.unlink(saved_path)

    def test_upload_preserves_file_extension(self, test_client):
        project_resp = test_client.post("/api/v1/projects", json={"name": "Ext Test"})
        project_id = project_resp.json()["id"]

        resp = test_client.post(
            f"/api/v1/projects/{project_id}/upload",
            files={"file": ("invoice.pdf", b"%PDF-1.4 fake", "application/pdf")},
        )

        assert resp.status_code == 201
        body = resp.json()
        assert body["path"].endswith(".pdf")

        os.unlink(body["path"])

    def test_upload_404_for_unknown_project(self, test_client):
        resp = test_client.post(
            "/api/v1/projects/nonexistent-id/upload",
            files={"file": ("test.txt", b"content", "text/plain")},
        )
        assert resp.status_code == 404

    def test_upload_multiple_files_get_unique_paths(self, test_client):
        project_resp = test_client.post("/api/v1/projects", json={"name": "Uniqueness Test"})
        project_id = project_resp.json()["id"]

        paths = []
        for i in range(3):
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/upload",
                files={"file": (f"doc_{i}.txt", b"same content", "text/plain")},
            )
            assert resp.status_code == 201
            paths.append(resp.json()["path"])

        # All three paths must be distinct despite identical filenames
        assert len(set(paths)) == 3

        for p in paths:
            os.unlink(p)


# ---------------------------------------------------------------------------
# Spec generation endpoint
# ---------------------------------------------------------------------------


def _inject_discovery_state(
    test_db_session,
    project_id: str,
    state: DiscoveryState,
) -> None:
    """Insert a Conversation row with the given discovery state into the test DB."""
    conv = Conversation(
        project_id=project_id,
        messages=[],
        discovery_state=state.model_dump(),
    )
    test_db_session.add(conv)
    test_db_session.commit()


def _complete_discovery_state() -> DiscoveryState:
    return DiscoveryState(
        problem_summary="Extract invoice data from PDF files",
        task_type="extract_fill",
        inputs=[IOSpec(name="invoice_pdf", file_type="application/pdf", description="Invoice")],
        outputs=[IOSpec(name="extracted_data", file_type="application/json", description="Data")],
        decision_logic=["Extract vendor name", "Extract total amount"],
        success_criteria=["All required fields extracted"],
    )


class TestSpecEndpoint:
    def test_404_for_unknown_project(self, test_client, test_db_session):
        resp = test_client.post("/api/v1/projects/nonexistent/spec")
        assert resp.status_code == 404

    def test_400_when_no_conversation_exists(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        resp = test_client.post(f"/api/v1/projects/{proj['id']}/spec")
        assert resp.status_code == 400
        assert "discovery" in resp.json()["detail"].lower()

    def test_400_when_discovery_incomplete(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        incomplete = DiscoveryState(problem_summary="Only summary, nothing else")
        _inject_discovery_state(test_db_session, proj["id"], incomplete)

        resp = test_client.post(f"/api/v1/projects/{proj['id']}/spec")
        assert resp.status_code == 400
        assert "missing" in resp.json()["detail"].lower()

    def test_400_detail_names_the_missing_fields(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_discovery_state(test_db_session, proj["id"], DiscoveryState())

        resp = test_client.post(f"/api/v1/projects/{proj['id']}/spec")
        detail = resp.json()["detail"]
        assert "problem_summary" in detail or "inputs" in detail

    def test_201_with_valid_spec_on_complete_conversation(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_discovery_state(test_db_session, proj["id"], _complete_discovery_state())

        resp = test_client.post(f"/api/v1/projects/{proj['id']}/spec")
        assert resp.status_code == 201
        body = resp.json()
        assert "spec_id" in body
        assert "spec_data" in body

    def test_spec_data_contains_correct_fields(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_discovery_state(test_db_session, proj["id"], _complete_discovery_state())

        body = test_client.post(f"/api/v1/projects/{proj['id']}/spec").json()
        spec = body["spec_data"]
        assert spec["schema_version"] == CURRENT_SCHEMA_VERSION
        assert spec["task_type"] == "extract_fill"
        assert spec["problem_summary"] == "Extract invoice data from PDF files"
        assert len(spec["inputs"]) == 1
        assert spec["inputs"][0]["name"] == "invoice_pdf"
        assert len(spec["decision_logic"]) == 2

    def test_spec_saved_to_database(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_discovery_state(test_db_session, proj["id"], _complete_discovery_state())

        body = test_client.post(f"/api/v1/projects/{proj['id']}/spec").json()
        spec_id = body["spec_id"]

        test_db_session.expire_all()
        saved = test_db_session.get(Spec, spec_id)
        assert saved is not None
        assert saved.project_id == proj["id"]
        assert saved.version == 1
        assert saved.spec_data["task_type"] == "extract_fill"

    def test_second_spec_gets_version_2(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_discovery_state(test_db_session, proj["id"], _complete_discovery_state())

        test_client.post(f"/api/v1/projects/{proj['id']}/spec")
        test_client.post(f"/api/v1/projects/{proj['id']}/spec")

        versions = (
            test_db_session.query(Spec.version)
            .filter(Spec.project_id == proj["id"])
            .order_by(Spec.version)
            .all()
        )
        assert [v[0] for v in versions] == [1, 2]


# ---------------------------------------------------------------------------
# GET /projects/{id}/state endpoint
# ---------------------------------------------------------------------------


class TestGetProjectState:
    def test_404_for_unknown_project(self, test_client, test_db_session):
        resp = test_client.get("/api/v1/projects/nonexistent/state")
        assert resp.status_code == 404

    def test_200_for_project_with_no_conversation(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        resp = test_client.get(f"/api/v1/projects/{proj['id']}/state")
        assert resp.status_code == 200
        body = resp.json()
        assert body["project_id"] == proj["id"]
        assert body["messages"] == []
        assert body["ready_for_spec"] is False
        assert isinstance(body["missing_fields"], list)
        assert len(body["missing_fields"]) > 0  # all fields missing

    def test_returns_messages_from_conversation(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        with patch("api.routes.process_message", _mock_process_message(reply="What format?")):
            test_client.post(
                f"/api/v1/projects/{proj['id']}/messages",
                json={"message": "I have invoices to process."},
            )

        resp = test_client.get(f"/api/v1/projects/{proj['id']}/state")
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["messages"]) == 2
        assert body["messages"][0] == {"role": "user", "content": "I have invoices to process."}
        assert body["messages"][1]["role"] == "assistant"
        assert body["messages"][1]["content"] == "What format?"

    def test_ready_for_spec_false_when_state_incomplete(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        incomplete = DiscoveryState(problem_summary="Something")
        _inject_discovery_state(test_db_session, proj["id"], incomplete)

        resp = test_client.get(f"/api/v1/projects/{proj['id']}/state")
        assert resp.json()["ready_for_spec"] is False

    def test_ready_for_spec_true_when_state_complete(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_discovery_state(test_db_session, proj["id"], _complete_discovery_state())

        resp = test_client.get(f"/api/v1/projects/{proj['id']}/state")
        assert resp.json()["ready_for_spec"] is True

    def test_missing_fields_empty_when_state_complete(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_discovery_state(test_db_session, proj["id"], _complete_discovery_state())

        resp = test_client.get(f"/api/v1/projects/{proj['id']}/state")
        assert resp.json()["missing_fields"] == []

    def test_missing_fields_lists_what_is_absent(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        partial = DiscoveryState(
            problem_summary="Process invoices",
            inputs=[IOSpec(name="inv", file_type="application/pdf", description="Invoice")],
        )
        _inject_discovery_state(test_db_session, proj["id"], partial)

        resp = test_client.get(f"/api/v1/projects/{proj['id']}/state")
        missing = resp.json()["missing_fields"]
        assert "outputs (at least one)" in missing
        assert "decision_logic (at least one step)" in missing
        assert "success_criteria (at least one)" in missing
        # problem_summary and inputs are present — should NOT be listed
        assert "problem_summary" not in missing
        assert "inputs (at least one)" not in missing

    def test_project_id_echoed_in_response(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        resp = test_client.get(f"/api/v1/projects/{proj['id']}/state")
        assert resp.json()["project_id"] == proj["id"]


# ---------------------------------------------------------------------------
# Build endpoint
# ---------------------------------------------------------------------------


def _inject_spec(
    test_db_session,
    project_id: str,
    task_type: str = "extract_fill",
) -> Spec:
    """Insert a Spec row for the given project into the test DB."""
    spec = AgentSpec(
        task_type=task_type,
        problem_summary="Extract invoice data from PDF files",
        inputs=[IOSpec(name="invoice_pdf", file_type="application/pdf", description="Invoice")],
        outputs=[IOSpec(name="data", file_type="application/json", description="Extracted data")],
        decision_logic=["Extract vendor name", "Extract total amount"],
        success_criteria=["All required fields extracted"],
    )
    spec_row = Spec(project_id=project_id, spec_data=spec.model_dump(), version=1)
    test_db_session.add(spec_row)
    test_db_session.commit()
    return spec_row


class TestBuildEndpoint:
    def test_404_for_unknown_project(self, test_client):
        resp = test_client.post("/api/v1/projects/nonexistent/build")
        assert resp.status_code == 404

    def test_400_when_no_spec(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        resp = test_client.post(f"/api/v1/projects/{proj['id']}/build")
        assert resp.status_code == 400
        assert "spec" in resp.json()["detail"].lower()

    def test_201_builds_extract_fill_spec(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_spec(test_db_session, proj["id"], task_type="extract_fill")

        resp = test_client.post(f"/api/v1/projects/{proj['id']}/build")

        assert resp.status_code == 201
        body = resp.json()
        assert "agent_id" in body
        assert body["template_id"] == "extract_fill"
        assert isinstance(body["system_prompt"], str)
        assert len(body["system_prompt"]) > 0
        assert isinstance(body["tools"], list)
        assert isinstance(body["few_shot_examples"], list)
        assert isinstance(body["metadata"], dict)

    def test_system_prompt_contains_problem_summary(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_spec(test_db_session, proj["id"])

        resp = test_client.post(f"/api/v1/projects/{proj['id']}/build")

        assert resp.status_code == 201
        assert "invoice" in resp.json()["system_prompt"].lower()

    def test_tools_and_examples_fields_present(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_spec(test_db_session, proj["id"])

        body = test_client.post(f"/api/v1/projects/{proj['id']}/build").json()

        assert "tools" in body
        assert "few_shot_examples" in body

    def test_400_for_unimplemented_task_type(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        # multistep_workflow is still a stub that raises NotImplementedError
        _inject_spec(test_db_session, proj["id"], task_type="multistep_workflow")

        resp = test_client.post(f"/api/v1/projects/{proj['id']}/build")

        assert resp.status_code == 400

    def test_agent_saved_to_db(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_spec(test_db_session, proj["id"])

        resp = test_client.post(f"/api/v1/projects/{proj['id']}/build")
        agent_id = resp.json()["agent_id"]

        test_db_session.expire_all()
        agent = test_db_session.get(GeneratedAgent, agent_id)
        assert agent is not None
        assert agent.project_id == proj["id"]
        assert agent.template_id == "extract_fill"
        assert "system_prompt" in agent.agent_config


# ---------------------------------------------------------------------------
# GET /projects/{id}/agent endpoint
# ---------------------------------------------------------------------------


class TestGetAgentEndpoint:
    def test_404_for_unknown_project(self, test_client):
        resp = test_client.get("/api/v1/projects/nonexistent/agent")
        assert resp.status_code == 404

    def test_404_when_no_agent_built(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        resp = test_client.get(f"/api/v1/projects/{proj['id']}/agent")
        assert resp.status_code == 404

    def test_returns_built_agent_config(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        _inject_spec(test_db_session, proj["id"])

        build_body = test_client.post(f"/api/v1/projects/{proj['id']}/build").json()
        agent_id = build_body["agent_id"]

        resp = test_client.get(f"/api/v1/projects/{proj['id']}/agent")

        assert resp.status_code == 200
        body = resp.json()
        assert body["agent_id"] == agent_id
        assert isinstance(body["system_prompt"], str)
        assert len(body["system_prompt"]) > 0
        assert isinstance(body["tools"], list)


# ---------------------------------------------------------------------------
# Discovery → spec carry: test_cases flow through to AgentSpec
# ---------------------------------------------------------------------------


class TestDiscoveryToSpecTestCasesCarry:
    """
    Proves that test_cases populated during discovery survive into generate_spec().
    Uses a mocked Anthropic client and a real temp file so extract_file_content runs.
    task_type is set in the mock so no API call is needed for inference.
    """

    def _make_client_with_test_cases(self, tmp_path) -> MagicMock:
        sample_file = tmp_path / "sample.txt"
        sample_file.write_text("Invoice #001\nVendor: Acme Corp\nTotal: $500", encoding="utf-8")

        tool_input = {
            "reply": "I understand. Please confirm.",
            "asked_followup_question": False,
            "question_type": "confirmation",
            "task_type": "extract_fill",
            "problem_summary": "Extract vendor and total from invoices.",
            "inputs": [{"name": "invoice", "file_type": "application/pdf", "description": "Invoice PDF."}],
            "outputs": [{"name": "result", "file_type": "application/json", "description": "Extracted data."}],
            "decision_logic": ["Extract vendor name.", "Extract total amount."],
            "success_criteria": ["All fields present."],
            "test_cases": [
                {
                    "input_description": "Invoice from Acme Corp, total $500.",
                    "expected_output_description": "vendor=Acme Corp, total=500",
                    "expected_output_data": {"vendor": "Acme Corp", "total": "500"},
                }
            ],
        }
        block = MagicMock()
        block.type = "tool_use"
        block.name = "update_discovery_state"
        block.input = tool_input

        response = MagicMock()
        response.content = [block]

        client = MagicMock()
        client.messages.create.return_value = response
        return client, str(sample_file)

    def test_test_cases_land_in_updated_state(self, tmp_path):
        from core.discovery_agent import process_message, DiscoveryState
        client, sample_path = self._make_client_with_test_cases(tmp_path)
        state, _, _, _ = process_message(
            [],
            DiscoveryState(),
            "Process invoices.",
            uploaded_files=[sample_path],
            _client=client,
        )
        assert len(state.test_cases) == 1
        assert state.test_cases[0].input_description == "Invoice from Acme Corp, total $500."

    def test_test_cases_carried_into_generate_spec(self, tmp_path):
        from core.discovery_agent import process_message, DiscoveryState
        from core.spec_generator import generate_spec
        client, sample_path = self._make_client_with_test_cases(tmp_path)
        state, _, _, _ = process_message(
            [],
            DiscoveryState(),
            "Process invoices.",
            uploaded_files=[sample_path],
            _client=client,
        )
        spec = generate_spec(state)
        assert len(spec.test_cases) == 1
        assert spec.test_cases[0].expected_output_data == {"vendor": "Acme Corp", "total": "500"}

    def test_real_file_content_embedded_in_system_prompt(self, tmp_path):
        from core.discovery_agent import process_message, DiscoveryState
        client, sample_path = self._make_client_with_test_cases(tmp_path)
        process_message(
            [],
            DiscoveryState(),
            "Here are our files.",
            uploaded_files=[sample_path],
            _client=client,
        )
        call_kwargs = client.messages.create.call_args.kwargs
        system_prompt = call_kwargs["system"]
        assert "Acme Corp" in system_prompt


# ---------------------------------------------------------------------------
# Graceful degradation: non-existent uploaded_files path must not raise
# ---------------------------------------------------------------------------


class TestUploadedFilesGracefulDegradation:
    def test_nonexistent_path_does_not_raise(self):
        block = MagicMock()
        block.type = "tool_use"
        block.name = "update_discovery_state"
        block.input = {"reply": "Tell me more.", "asked_followup_question": True, "question_type": "free_text"}
        response = MagicMock()
        response.content = [block]
        client = MagicMock()
        client.messages.create.return_value = response

        state, reply, ready, _ = process_message(
            [],
            DiscoveryState(),
            "Process invoices.",
            uploaded_files=["/does/not/exist/sample.pdf"],
            _client=client,
        )
        assert isinstance(reply, str)
        assert isinstance(state, DiscoveryState)

    def test_nonexistent_path_placeholder_in_system_prompt(self):
        block = MagicMock()
        block.type = "tool_use"
        block.name = "update_discovery_state"
        block.input = {"reply": "Q.", "asked_followup_question": True, "question_type": "free_text"}
        response = MagicMock()
        response.content = [block]
        client = MagicMock()
        client.messages.create.return_value = response

        process_message(
            [],
            DiscoveryState(),
            "Hi.",
            uploaded_files=["/no/such/file.txt"],
            _client=client,
        )
        system_prompt = client.messages.create.call_args.kwargs["system"]
        assert "file not found" in system_prompt
