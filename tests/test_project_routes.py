"""Tests for the new project-management API endpoints and upload filename handling."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from storage.db import get_db
from storage.models import Base, GeneratedAgent, Project, Spec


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

    def test_upload_deduplicates_same_filename(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()

        resp1 = test_client.post(
            f"/api/v1/projects/{proj['id']}/upload",
            files=[("file", ("klever_dup_test.pdf", b"first", "application/pdf"))],
        )
        resp2 = test_client.post(
            f"/api/v1/projects/{proj['id']}/upload",
            files=[("file", ("klever_dup_test.pdf", b"second", "application/pdf"))],
        )

        assert resp1.status_code == 201
        assert resp2.status_code == 201
        path1 = resp1.json()["path"]
        path2 = resp2.json()["path"]
        # Files must not overwrite each other
        assert path1 != path2
        # Both paths preserve the original stem
        assert "klever_dup_test" in path1
        assert "klever_dup_test" in path2
