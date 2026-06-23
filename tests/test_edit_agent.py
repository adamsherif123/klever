"""Tests for POST /projects/{id}/edit — agent spec editing."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from storage.db import get_db
from storage.models import Base, GeneratedAgent, Project, Spec

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_MINIMAL_SPEC_DATA = {
    "schema_version": "1.0",
    "task_type": "extract_fill",
    "problem_summary": "Extract invoice data from PDFs",
    "inputs": [{"name": "invoice_pdf", "file_type": "application/pdf", "description": "Invoice PDF"}],
    "outputs": [{"name": "extracted_data", "file_type": "application/json", "description": "Extracted fields"}],
    "decision_logic": ["Extract vendor name", "Extract total amount"],
    "tools_required": [],
    "edge_cases": [],
    "success_criteria": ["All fields extracted"],
    "test_cases": [],
    "expected_output_fields": ["vendor_name", "total_amount"],
}

_MINIMAL_AGENT_CONFIG = {
    "system_prompt": "You are an extraction agent.",
    "tools": [],
    "few_shot_examples": [],
    "metadata": {"template_id": "extract_fill"},
}


@pytest.fixture()
def test_db_session():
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
def test_client(test_db_session):
    def override():
        try:
            yield test_db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _setup_project_with_agent(test_client, test_db_session):
    """Create a project, add spec v1 and an agent, return project_id."""
    proj = test_client.post("/api/v1/projects", json={"name": "Invoice Agent"}).json()
    project_id = proj["id"]

    spec_row = Spec(project_id=project_id, spec_data=_MINIMAL_SPEC_DATA, version=1)
    test_db_session.add(spec_row)
    test_db_session.flush()

    agent_row = GeneratedAgent(
        project_id=project_id,
        spec_id=spec_row.id,
        template_id="extract_fill",
        agent_config=_MINIMAL_AGENT_CONFIG,
    )
    test_db_session.add(agent_row)
    test_db_session.commit()
    return project_id


def _mock_claude_returning(spec_data: dict) -> MagicMock:
    """Return a mock Anthropic client whose messages.create() returns spec_data as JSON."""
    block = MagicMock()
    block.text = json.dumps(spec_data)
    response = MagicMock()
    response.content = [block]
    client = MagicMock()
    client.messages.create.return_value = response
    return client


# ---------------------------------------------------------------------------
# POST /projects/{id}/edit — happy path
# ---------------------------------------------------------------------------


class TestEditAgent:
    def test_valid_edit_returns_200_with_new_spec_version(
        self, test_client, test_db_session
    ):
        project_id = _setup_project_with_agent(test_client, test_db_session)
        updated_spec = {
            **_MINIMAL_SPEC_DATA,
            "expected_output_fields": ["vendor_name", "total_amount", "currency"],
        }
        mock_client = _mock_claude_returning(updated_spec)

        with patch("api.routes._call_claude_for_spec_update", return_value=json.dumps(updated_spec)):
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/edit",
                json={"change_description": "also extract the currency field"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["spec_version"] == 2
        assert data["agent_id"] is not None
        assert data["template_id"] == "extract_fill"

    def test_edit_saves_new_spec_record(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)
        updated_spec = {**_MINIMAL_SPEC_DATA, "problem_summary": "Updated problem"}

        with patch("api.routes._call_claude_for_spec_update", return_value=json.dumps(updated_spec)):
            test_client.post(
                f"/api/v1/projects/{project_id}/edit",
                json={"change_description": "update problem summary"},
            )

        specs = (
            test_db_session.query(Spec)
            .filter(Spec.project_id == project_id)
            .order_by(Spec.version.desc())
            .all()
        )
        assert len(specs) == 2
        assert specs[0].version == 2
        assert specs[0].spec_data["problem_summary"] == "Updated problem"

    def test_edit_saves_new_agent_record(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes._call_claude_for_spec_update", return_value=json.dumps(_MINIMAL_SPEC_DATA)):
            test_client.post(
                f"/api/v1/projects/{project_id}/edit",
                json={"change_description": "no real change"},
            )

        agents = (
            test_db_session.query(GeneratedAgent)
            .filter(GeneratedAgent.project_id == project_id)
            .all()
        )
        assert len(agents) == 2

    def test_get_agent_returns_most_recent_after_edit(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes._call_claude_for_spec_update", return_value=json.dumps(_MINIMAL_SPEC_DATA)):
            edit_resp = test_client.post(
                f"/api/v1/projects/{project_id}/edit",
                json={"change_description": "no real change"},
            )

        new_agent_id = edit_resp.json()["agent_id"]
        get_resp = test_client.get(f"/api/v1/projects/{project_id}/agent")

        assert get_resp.status_code == 200
        assert get_resp.json()["agent_id"] == new_agent_id

    def test_get_agent_summary_reflects_updated_spec(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)
        updated_spec = {**_MINIMAL_SPEC_DATA, "problem_summary": "Revised: extract invoice data plus currency"}

        with patch("api.routes._call_claude_for_spec_update", return_value=json.dumps(updated_spec)):
            test_client.post(
                f"/api/v1/projects/{project_id}/edit",
                json={"change_description": "also extract currency"},
            )

        summary = test_client.get(f"/api/v1/projects/{project_id}/agent/summary").json()
        assert summary["problem_summary"] == "Revised: extract invoice data plus currency"


# ---------------------------------------------------------------------------
# POST /projects/{id}/edit — error cases
# ---------------------------------------------------------------------------


class TestEditAgentErrors:
    def test_edit_404_for_unknown_project(self, test_client, test_db_session):
        resp = test_client.post(
            "/api/v1/projects/does-not-exist/edit",
            json={"change_description": "anything"},
        )
        assert resp.status_code == 404

    def test_edit_400_when_no_spec_exists(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "Empty"}).json()

        resp = test_client.post(
            f"/api/v1/projects/{proj['id']}/edit",
            json={"change_description": "anything"},
        )

        assert resp.status_code == 400
        assert "spec" in resp.json()["detail"].lower()

    def test_edit_400_when_no_agent_exists(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "Spec only"}).json()
        spec_row = Spec(project_id=proj["id"], spec_data=_MINIMAL_SPEC_DATA, version=1)
        test_db_session.add(spec_row)
        test_db_session.commit()

        resp = test_client.post(
            f"/api/v1/projects/{proj['id']}/edit",
            json={"change_description": "anything"},
        )

        assert resp.status_code == 400
        assert "agent" in resp.json()["detail"].lower()

    def test_edit_400_when_claude_returns_unparseable_text(
        self, test_client, test_db_session
    ):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes._call_claude_for_spec_update", return_value="I cannot update this."):
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/edit",
                json={"change_description": "do something"},
            )

        assert resp.status_code == 400
        assert "parse" in resp.json()["detail"].lower()

    def test_edit_400_when_claude_returns_invalid_agentspec(
        self, test_client, test_db_session
    ):
        project_id = _setup_project_with_agent(test_client, test_db_session)
        # Missing required 'task_type' field
        bad_spec = {"schema_version": "1.0", "problem_summary": "Missing task_type"}

        with patch("api.routes._call_claude_for_spec_update", return_value=json.dumps(bad_spec)):
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/edit",
                json={"change_description": "break things"},
            )

        assert resp.status_code == 400
        assert "validation" in resp.json()["detail"].lower()
