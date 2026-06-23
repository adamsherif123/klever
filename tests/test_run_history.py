"""Tests for run history storage, API endpoints, and streaming save behaviour."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from core.sandbox import FLAG_ERROR, FLAG_MISSING, FLAG_OK, FileResult
from storage.db import get_db
from storage.models import Base, GeneratedAgent, Project, RunHistory, Spec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


_MINIMAL_SPEC_DATA = {
    "schema_version": "1.0",
    "task_type": "extract_fill",
    "problem_summary": "Extract data",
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


def _setup_project_with_agent(test_client, test_db_session) -> str:
    proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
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


def _make_async_gen(results):
    async def _agen(*args, **kwargs):
        for r in results:
            yield r
    return _agen


# ---------------------------------------------------------------------------
# RunHistory model tests
# ---------------------------------------------------------------------------


class TestRunHistoryModel:
    def test_can_create_and_retrieve(self, test_db_session):
        project = Project(name="Test Project")
        test_db_session.add(project)
        test_db_session.flush()

        run = RunHistory(
            project_id=project.id,
            file_count=3,
            ok_count=2,
            review_count=1,
            error_count=0,
            results=[{"filename": "a.txt", "status": "ok"}],
            duration_seconds=12.5,
        )
        test_db_session.add(run)
        test_db_session.commit()

        fetched = test_db_session.get(RunHistory, run.id)
        assert fetched is not None
        assert fetched.file_count == 3
        assert fetched.ok_count == 2
        assert fetched.review_count == 1
        assert fetched.error_count == 0
        assert fetched.results == [{"filename": "a.txt", "status": "ok"}]
        assert fetched.duration_seconds == 12.5
        assert fetched.project_id == project.id

    def test_has_auto_uuid_and_timestamp(self, test_db_session):
        project = Project(name="P")
        test_db_session.add(project)
        test_db_session.flush()

        run = RunHistory(
            project_id=project.id,
            file_count=1, ok_count=1, review_count=0, error_count=0,
            results=[], duration_seconds=5.0,
        )
        test_db_session.add(run)
        test_db_session.commit()

        assert run.id is not None
        assert len(run.id) == 36  # UUID format
        assert run.created_at is not None


# ---------------------------------------------------------------------------
# GET /projects/{id}/runs
# ---------------------------------------------------------------------------


class TestListRunHistory:
    def test_returns_empty_list_when_no_runs(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs")

        assert resp.status_code == 200
        assert resp.json() == []

    def test_returns_summaries_ordered_by_created_at_desc(
        self, test_client, test_db_session
    ):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        for i in range(3):
            run = RunHistory(
                project_id=project_id,
                file_count=i + 1,
                ok_count=i,
                review_count=0,
                error_count=0,
                results=[],
                duration_seconds=float(i),
                created_at=_now_utc() - timedelta(hours=3 - i),
            )
            test_db_session.add(run)
        test_db_session.commit()

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs")

        assert resp.status_code == 200
        runs = resp.json()
        assert len(runs) == 3
        # Most recent first
        for i in range(len(runs) - 1):
            assert runs[i]["created_at"] >= runs[i + 1]["created_at"]

    def test_capped_at_10(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        for _ in range(11):
            test_db_session.add(RunHistory(
                project_id=project_id,
                file_count=1, ok_count=1, review_count=0, error_count=0,
                results=[], duration_seconds=1.0,
            ))
        test_db_session.commit()

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs")

        assert resp.status_code == 200
        assert len(resp.json()) == 10

    def test_returns_required_summary_fields(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        test_db_session.add(RunHistory(
            project_id=project_id,
            file_count=5, ok_count=4, review_count=1, error_count=0,
            results=[], duration_seconds=8.3,
        ))
        test_db_session.commit()

        runs = test_client.get(f"/api/v1/projects/{project_id}/runs").json()
        r = runs[0]

        for field in ("id", "created_at", "file_count", "ok_count", "review_count",
                      "error_count", "duration_seconds"):
            assert field in r, f"Missing field: {field}"
        assert r["file_count"] == 5
        assert r["ok_count"] == 4
        assert r["review_count"] == 1
        assert r["duration_seconds"] == 8.3

    def test_404_for_unknown_project(self, test_client):
        resp = test_client.get("/api/v1/projects/nonexistent/runs")
        assert resp.status_code == 404

    def test_only_returns_runs_for_this_project(self, test_client, test_db_session):
        pid_a = _setup_project_with_agent(test_client, test_db_session)
        pid_b = _setup_project_with_agent(test_client, test_db_session)

        test_db_session.add(RunHistory(
            project_id=pid_a, file_count=2, ok_count=2, review_count=0,
            error_count=0, results=[], duration_seconds=1.0,
        ))
        test_db_session.add(RunHistory(
            project_id=pid_b, file_count=3, ok_count=3, review_count=0,
            error_count=0, results=[], duration_seconds=2.0,
        ))
        test_db_session.commit()

        runs_a = test_client.get(f"/api/v1/projects/{pid_a}/runs").json()
        assert len(runs_a) == 1
        assert runs_a[0]["file_count"] == 2


# ---------------------------------------------------------------------------
# GET /projects/{id}/runs/{run_id}/csv
# ---------------------------------------------------------------------------


class TestRunHistoryCsv:
    def test_returns_csv_content_type(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        run = RunHistory(
            project_id=project_id, file_count=1, ok_count=1,
            review_count=0, error_count=0, duration_seconds=1.0,
            results=[{
                "filename": "a.txt", "status": "ok",
                "extracted_fields": {"vendor": "Acme"},
                "review_flag": "OK", "error_message": None, "raw_response": "{}",
            }],
        )
        test_db_session.add(run)
        test_db_session.commit()

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs/{run.id}/csv")

        assert resp.status_code == 200
        assert "text/csv" in resp.headers["content-type"]
        assert "attachment" in resp.headers.get("content-disposition", "")

    def test_csv_has_correct_columns_and_row_count(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        run = RunHistory(
            project_id=project_id, file_count=2, ok_count=2,
            review_count=0, error_count=0, duration_seconds=5.0,
            results=[
                {
                    "filename": "a.txt", "status": "ok",
                    "extracted_fields": {"vendor": "Acme", "total": "$500"},
                    "review_flag": "OK", "error_message": None, "raw_response": "{}",
                },
                {
                    "filename": "b.txt", "status": "ok",
                    "extracted_fields": {"vendor": "Beta", "total": "$200"},
                    "review_flag": "OK", "error_message": None, "raw_response": "{}",
                },
            ],
        )
        test_db_session.add(run)
        test_db_session.commit()

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs/{run.id}/csv")

        lines = resp.text.splitlines()
        assert len(lines) == 3  # header + 2 data rows
        header = lines[0]
        assert "Filename" in header
        assert "Vendor" in header
        assert "Total" in header
        assert "Review Flag" in header
        assert "Acme" in lines[1]
        assert "Beta" in lines[2]

    def test_csv_error_rows_have_empty_field_columns(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        run = RunHistory(
            project_id=project_id, file_count=2, ok_count=1,
            review_count=0, error_count=1, duration_seconds=3.0,
            results=[
                {
                    "filename": "good.txt", "status": "ok",
                    "extracted_fields": {"vendor": "Acme"},
                    "review_flag": "OK", "error_message": None, "raw_response": "{}",
                },
                {
                    "filename": "bad.txt", "status": "error",
                    "extracted_fields": {},
                    "review_flag": "ERROR", "error_message": "Parse failed", "raw_response": "",
                },
            ],
        )
        test_db_session.add(run)
        test_db_session.commit()

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs/{run.id}/csv")

        import csv as csv_mod, io as io_mod
        reader = list(csv_mod.reader(io_mod.StringIO(resp.text)))
        assert len(reader) == 3
        vendor_idx = reader[0].index("Vendor")
        assert reader[1][vendor_idx] == "Acme"
        assert reader[2][vendor_idx] == ""  # empty for error row
        assert "Parse failed" in reader[2]

    def test_csv_filename_excluded_from_dynamic_columns(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        run = RunHistory(
            project_id=project_id, file_count=1, ok_count=1,
            review_count=0, error_count=0, duration_seconds=1.0,
            results=[{
                "filename": "t.txt", "status": "ok",
                "extracted_fields": {"filename": "t.txt", "vendor": "Acme"},
                "review_flag": "OK", "error_message": None, "raw_response": "{}",
            }],
        )
        test_db_session.add(run)
        test_db_session.commit()

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs/{run.id}/csv")

        header = resp.text.splitlines()[0]
        assert header.count("Filename") == 1
        assert "Vendor" in header

    def test_404_for_unknown_run(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)
        resp = test_client.get(f"/api/v1/projects/{project_id}/runs/nonexistent/csv")
        assert resp.status_code == 404

    def test_404_when_run_belongs_to_different_project(self, test_client, test_db_session):
        pid_a = _setup_project_with_agent(test_client, test_db_session)
        pid_b = _setup_project_with_agent(test_client, test_db_session)

        run = RunHistory(
            project_id=pid_a, file_count=1, ok_count=1,
            review_count=0, error_count=0, results=[], duration_seconds=1.0,
        )
        test_db_session.add(run)
        test_db_session.commit()

        # Try to access pid_a's run via pid_b
        resp = test_client.get(f"/api/v1/projects/{pid_b}/runs/{run.id}/csv")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Streaming endpoint saves run history
# ---------------------------------------------------------------------------


class TestStreamingSavesHistory:
    def test_run_history_record_created_after_stream(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="t.txt", status="ok",
                    extracted_fields={"vendor": "Acme"},
                    review_flag=FLAG_OK, error_message=None, raw_response="{}",
                )
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/stream",
                files=[("files", ("t.txt", b"content", "text/plain"))],
            )

        assert resp.status_code == 200

        run = (
            test_db_session.query(RunHistory)
            .filter(RunHistory.project_id == project_id)
            .first()
        )
        assert run is not None
        assert run.file_count == 1
        assert run.ok_count == 1
        assert run.review_count == 0
        assert run.error_count == 0
        assert len(run.results) == 1
        assert run.results[0]["filename"] == "t.txt"
        assert run.duration_seconds >= 0

    def test_run_history_counts_all_statuses(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="ok.txt", status="ok",
                    extracted_fields={}, review_flag=FLAG_OK,
                    error_message=None, raw_response="{}",
                ),
                FileResult(
                    filename="miss.txt", status="review_missing_fields",
                    extracted_fields={}, review_flag=FLAG_MISSING,
                    error_message=None, raw_response="{}",
                ),
                FileResult(
                    filename="err.txt", status="error",
                    extracted_fields={}, review_flag=FLAG_ERROR,
                    error_message="oops", raw_response="",
                ),
            ])
            test_client.post(
                f"/api/v1/projects/{project_id}/run/stream",
                files=[
                    ("files", ("ok.txt", b"a", "text/plain")),
                    ("files", ("miss.txt", b"b", "text/plain")),
                    ("files", ("err.txt", b"c", "text/plain")),
                ],
            )

        run = (
            test_db_session.query(RunHistory)
            .filter(RunHistory.project_id == project_id)
            .first()
        )
        assert run.file_count == 3
        assert run.ok_count == 1
        assert run.review_count == 1
        assert run.error_count == 1

    def test_run_appears_in_list_after_streaming(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="f.txt", status="ok", extracted_fields={},
                    review_flag=FLAG_OK, error_message=None, raw_response="{}",
                )
            ])
            test_client.post(
                f"/api/v1/projects/{project_id}/run/stream",
                files=[("files", ("f.txt", b"content", "text/plain"))],
            )

        runs = test_client.get(f"/api/v1/projects/{project_id}/runs").json()
        assert len(runs) == 1
        assert runs[0]["file_count"] == 1
        assert runs[0]["ok_count"] == 1
