"""Tests for the new project-management API endpoints and upload filename handling."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from api.routes import _file_type_label
from storage.db import get_db
from storage.models import Base, Conversation, GeneratedAgent, Project, RunHistory, Spec


# ---------------------------------------------------------------------------
# Shared minimal data helpers
# ---------------------------------------------------------------------------

_MINIMAL_SPEC_DATA = {
    "schema_version": "1.0",
    "task_type": "extract_fill",
    "problem_summary": "Extract invoice data",
    "inputs": [],
    "outputs": [],
    "decision_logic": [],
    "tools_required": [],
    "edge_cases": [],
    "success_criteria": [],
    "test_cases": [],
    "expected_output_fields": [],
}

_MINIMAL_AGENT_CONFIG = {
    "system_prompt": "You are an agent.",
    "tools": [],
    "few_shot_examples": [],
    "metadata": {"template_id": "extract_fill"},
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# GET /projects — status derivation
# ---------------------------------------------------------------------------


class TestListProjects:
    def test_discovery_status_when_no_spec_or_agent(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "Invoice Agent"}).json()

        resp = test_client.get("/api/v1/projects")

        assert resp.status_code == 200
        items = resp.json()
        item = next(x for x in items if x["id"] == proj["id"])
        assert item["status"] == "Discovery"
        assert item["name"] == "Invoice Agent"

    def test_spec_ready_status_when_spec_exists_but_no_agent(
        self, test_client, test_db_session
    ):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()

        spec_row = Spec(
            project_id=proj["id"],
            spec_data=_MINIMAL_SPEC_DATA,
            version=1,
        )
        test_db_session.add(spec_row)
        test_db_session.commit()

        resp = test_client.get("/api/v1/projects")

        item = next(x for x in resp.json() if x["id"] == proj["id"])
        assert item["status"] == "Spec ready"

    def test_agent_built_status_when_generated_agent_exists(
        self, test_client, test_db_session
    ):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()

        spec_row = Spec(
            project_id=proj["id"],
            spec_data=_MINIMAL_SPEC_DATA,
            version=1,
        )
        test_db_session.add(spec_row)
        test_db_session.flush()

        agent_row = GeneratedAgent(
            project_id=proj["id"],
            spec_id=spec_row.id,
            template_id="extract_fill",
            agent_config=_MINIMAL_AGENT_CONFIG,
        )
        test_db_session.add(agent_row)
        test_db_session.commit()

        resp = test_client.get("/api/v1/projects")

        item = next(x for x in resp.json() if x["id"] == proj["id"])
        assert item["status"] == "Agent built"

    def test_list_returns_all_projects(self, test_client, test_db_session):
        ids = set()
        for name in ("Alpha", "Beta", "Gamma"):
            ids.add(test_client.post("/api/v1/projects", json={"name": name}).json()["id"])

        resp = test_client.get("/api/v1/projects")

        assert resp.status_code == 200
        returned_ids = {p["id"] for p in resp.json()}
        assert ids.issubset(returned_ids)

    def test_list_includes_required_fields(self, test_client, test_db_session):
        test_client.post("/api/v1/projects", json={"name": "P"}).json()

        item = test_client.get("/api/v1/projects").json()[0]

        for field in ("id", "name", "created_at", "status"):
            assert field in item


# ---------------------------------------------------------------------------
# PATCH /projects/{id} — name update
# ---------------------------------------------------------------------------


class TestUpdateProject:
    def test_patch_updates_name_and_returns_200(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "Old name"}).json()

        resp = test_client.patch(
            f"/api/v1/projects/{proj['id']}",
            json={"name": "Invoice Extractor"},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["name"] == "Invoice Extractor"
        assert body["id"] == proj["id"]

    def test_patch_persists_to_database(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "Old"}).json()

        test_client.patch(
            f"/api/v1/projects/{proj['id']}",
            json={"name": "Support Ticket Classifier"},
        )

        row = test_db_session.get(Project, proj["id"])
        assert row.name == "Support Ticket Classifier"

    def test_patch_404_for_unknown_project(self, test_client):
        resp = test_client.patch(
            "/api/v1/projects/does-not-exist",
            json={"name": "Anything"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /projects/{id}/upload — filename preservation and deduplication
# ---------------------------------------------------------------------------


class TestUploadFilenames:
    def test_upload_preserves_original_filename_in_path(
        self, test_client, test_db_session
    ):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()

        resp = test_client.post(
            f"/api/v1/projects/{proj['id']}/upload",
            files=[("file", ("invoice_march.pdf", b"pdf content", "application/pdf"))],
        )

        assert resp.status_code == 201
        data = resp.json()
        # The saved path must contain the original filename stem
        assert "invoice_march" in data["path"]
        # The original_name field is always the unchanged original
        assert data["original_name"] == "invoice_march.pdf"

    def test_upload_overwrites_same_filename(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()

        resp1 = test_client.post(
            f"/api/v1/projects/{proj['id']}/upload",
            files=[("file", ("klever_dup_test.pdf", b"first upload", "application/pdf"))],
        )
        resp2 = test_client.post(
            f"/api/v1/projects/{proj['id']}/upload",
            files=[("file", ("klever_dup_test.pdf", b"second upload", "application/pdf"))],
        )

        assert resp1.status_code == 201
        assert resp2.status_code == 201
        path1 = resp1.json()["path"]
        path2 = resp2.json()["path"]

        # Overwrite: same path, no _1 suffix
        assert path1 == path2
        assert "_1" not in path2

        # The file on disk contains the second upload's content
        from pathlib import Path as _Path
        assert _Path(path2).read_bytes() == b"second upload"


# ---------------------------------------------------------------------------
# GET /projects/{id}/agent/summary
# ---------------------------------------------------------------------------

_RICH_SPEC_DATA = {
    "schema_version": "1.0",
    "task_type": "classify_route",
    "problem_summary": "Classify support tickets to the correct team.",
    "inputs": [
        {"name": "ticket", "file_type": "text/plain", "description": "Support ticket"},
        {"name": "attachment", "file_type": "application/pdf", "description": "Attachment"},
    ],
    "outputs": [
        {"name": "result", "file_type": "application/json",
         "description": "Category and confidence score"},
    ],
    "decision_logic": [
        "Read the ticket subject and body.",
        "Identify the product area mentioned.",
        "Assign to the matching team queue.",
    ],
    "tools_required": [],
    "edge_cases": [],
    "success_criteria": [],
    "test_cases": [],
    "expected_output_fields": [],
}

_RICH_AGENT_CONFIG = {
    "system_prompt": "You are a classifier.",
    "tools": [{"name": "ticket_lookup", "description": "Look up ticket"}],
    "few_shot_examples": [],
    "metadata": {"template_id": "classify_route"},
}


def _setup_rich_project(test_client, test_db_session) -> str:
    proj = test_client.post("/api/v1/projects", json={"name": "Support Ticket Classifier"}).json()
    project_id = proj["id"]

    spec_row = Spec(project_id=project_id, spec_data=_RICH_SPEC_DATA, version=1)
    test_db_session.add(spec_row)
    test_db_session.flush()

    agent_row = GeneratedAgent(
        project_id=project_id,
        spec_id=spec_row.id,
        template_id="classify_route",
        agent_config=_RICH_AGENT_CONFIG,
    )
    test_db_session.add(agent_row)
    test_db_session.commit()
    return project_id


class TestAgentSummary:
    def test_404_when_no_agent_exists(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "Empty"}).json()
        resp = test_client.get(f"/api/v1/projects/{proj['id']}/agent/summary")
        assert resp.status_code == 404

    def test_returns_correct_shape_and_values(self, test_client, test_db_session):
        project_id = _setup_rich_project(test_client, test_db_session)

        resp = test_client.get(f"/api/v1/projects/{project_id}/agent/summary")

        assert resp.status_code == 200
        data = resp.json()
        assert data["agent_name"] == "Support Ticket Classifier"
        assert data["task_type"] == "classify_route"
        assert data["template_id"] == "classify_route"
        assert "Classify support tickets" in data["problem_summary"]
        assert "Text file" in data["input_types"]
        assert "PDF" in data["input_types"]
        assert data["output_description"] == "Category and confidence score"
        assert len(data["decision_logic"]) == 3
        assert data["tools"] == ["ticket_lookup"]
        assert data["total_runs"] == 0
        assert data["total_files_processed"] == 0
        assert data["last_run_at"] is None
        assert data["ok_rate"] is None

    def test_total_runs_and_files_processed(self, test_client, test_db_session):
        project_id = _setup_rich_project(test_client, test_db_session)

        for i in range(3):
            test_db_session.add(RunHistory(
                project_id=project_id,
                file_count=10, ok_count=8, review_count=1, error_count=1,
                results=[], duration_seconds=5.0,
            ))
        test_db_session.commit()

        data = test_client.get(f"/api/v1/projects/{project_id}/agent/summary").json()

        assert data["total_runs"] == 3
        assert data["total_files_processed"] == 30
        assert data["last_run_at"] is not None

    def test_ok_rate_across_multiple_runs(self, test_client, test_db_session):
        project_id = _setup_rich_project(test_client, test_db_session)

        # Run 1: 4/10 ok, Run 2: 6/10 ok → 10/20 = 0.5
        test_db_session.add(RunHistory(
            project_id=project_id,
            file_count=10, ok_count=4, review_count=3, error_count=3,
            results=[], duration_seconds=5.0,
        ))
        test_db_session.add(RunHistory(
            project_id=project_id,
            file_count=10, ok_count=6, review_count=2, error_count=2,
            results=[], duration_seconds=5.0,
        ))
        test_db_session.commit()

        data = test_client.get(f"/api/v1/projects/{project_id}/agent/summary").json()

        assert data["ok_rate"] == 0.5

    def test_ok_rate_is_none_when_no_files_processed(self, test_client, test_db_session):
        project_id = _setup_rich_project(test_client, test_db_session)

        data = test_client.get(f"/api/v1/projects/{project_id}/agent/summary").json()

        assert data["ok_rate"] is None

    def test_last_run_at_reflects_most_recent_run(self, test_client, test_db_session):
        from datetime import datetime, timedelta, timezone
        project_id = _setup_rich_project(test_client, test_db_session)

        old = datetime.now(timezone.utc) - timedelta(days=2)
        new = datetime.now(timezone.utc) - timedelta(hours=1)

        test_db_session.add(RunHistory(
            project_id=project_id, file_count=1, ok_count=1,
            review_count=0, error_count=0, results=[], duration_seconds=1.0,
            created_at=old,
        ))
        test_db_session.add(RunHistory(
            project_id=project_id, file_count=2, ok_count=2,
            review_count=0, error_count=0, results=[], duration_seconds=2.0,
            created_at=new,
        ))
        test_db_session.commit()

        data = test_client.get(f"/api/v1/projects/{project_id}/agent/summary").json()

        # last_run_at should be the more recent run (not the old one)
        last = datetime.fromisoformat(data["last_run_at"])
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        new_utc = new.astimezone(timezone.utc)
        diff = abs((last - new_utc).total_seconds())
        assert diff < 5  # within 5 seconds


# ---------------------------------------------------------------------------
# DELETE /projects/{id}
# ---------------------------------------------------------------------------


class TestDeleteProject:
    def test_returns_204_and_project_removed_from_db(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "To Delete"}).json()
        project_id = proj["id"]

        resp = test_client.delete(f"/api/v1/projects/{project_id}")

        assert resp.status_code == 204
        assert test_db_session.get(Project, project_id) is None

    def test_returns_404_for_nonexistent_project(self, test_client):
        resp = test_client.delete("/api/v1/projects/does-not-exist")

        assert resp.status_code == 404

    def test_deleted_project_absent_from_list(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "Deletable"}).json()
        project_id = proj["id"]

        test_client.delete(f"/api/v1/projects/{project_id}")

        ids = [p["id"] for p in test_client.get("/api/v1/projects").json()]
        assert project_id not in ids

    def test_cascade_deletes_all_related_records(self, test_client, test_db_session):
        """Deleting a project must cascade-remove Conversation, Spec, GeneratedAgent,
        and RunHistory rows that belong to it."""
        proj = test_client.post("/api/v1/projects", json={"name": "Cascade Test"}).json()
        project_id = proj["id"]

        # Conversation
        convo = Conversation(project_id=project_id, messages=[])
        test_db_session.add(convo)
        test_db_session.flush()
        convo_id = convo.id

        # Spec
        spec = Spec(project_id=project_id, spec_data=_MINIMAL_SPEC_DATA, version=1)
        test_db_session.add(spec)
        test_db_session.flush()
        spec_id = spec.id

        # GeneratedAgent (depends on Spec)
        agent = GeneratedAgent(
            project_id=project_id,
            spec_id=spec_id,
            template_id="extract_fill",
            agent_config=_MINIMAL_AGENT_CONFIG,
        )
        test_db_session.add(agent)
        test_db_session.flush()
        agent_id = agent.id

        # RunHistory
        run = RunHistory(
            project_id=project_id,
            file_count=2, ok_count=2, review_count=0, error_count=0,
            results=[], duration_seconds=1.0,
        )
        test_db_session.add(run)
        test_db_session.commit()
        run_id = run.id

        resp = test_client.delete(f"/api/v1/projects/{project_id}")
        assert resp.status_code == 204

        # Expire session cache so we read fresh from DB
        test_db_session.expire_all()

        assert test_db_session.get(Project, project_id) is None
        assert test_db_session.get(Conversation, convo_id) is None
        assert test_db_session.get(Spec, spec_id) is None
        assert test_db_session.get(GeneratedAgent, agent_id) is None
        assert test_db_session.get(RunHistory, run_id) is None


class TestFileTypeLabel:
    def test_known_mime_types_map_to_readable_labels(self):
        assert _file_type_label("application/pdf") == "PDF"
        assert _file_type_label("text/plain") == "Text file"
        assert _file_type_label("text/csv") == "CSV"
        assert _file_type_label("application/json") == "JSON"
        assert _file_type_label("image/png") == "PNG image"
        assert _file_type_label("image/jpeg") == "JPEG image"
        assert _file_type_label("any") == "Any file"

    def test_unknown_type_returned_unchanged(self):
        assert _file_type_label("custom/type") == "custom/type"
        assert _file_type_label("application/octet-stream") == "application/octet-stream"

    def test_case_insensitive(self):
        assert _file_type_label("Application/PDF") == "PDF"
        assert _file_type_label("TEXT/PLAIN") == "Text file"

    def test_office_and_image_mime_types(self):
        docx = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        xlsx = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        pptx = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        assert _file_type_label(docx) == "Word document"
        assert _file_type_label("application/msword") == "Word document"
        assert _file_type_label(xlsx) == "Excel file"
        assert _file_type_label("application/vnd.ms-excel") == "Excel file"
        assert _file_type_label(pptx) == "PowerPoint file"
        assert _file_type_label("image/jpg") == "JPEG image"
