"""
FastAPI route definitions.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, List, Optional

import anthropic
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

_CONCURRENCY_LIMIT = int(os.environ.get("KLEVER_CONCURRENCY_LIMIT", "10"))
_logger = logging.getLogger(__name__)

from core.builder import Builder
from core.sheets_connector import GoogleSheetsConnector
from core.discovery_agent import DiscoveryState, process_message
from core.sandbox import FileResult, Sandbox, _parse_json_response
from core.spec_generator import generate_project_name as _generate_project_name
from core.spec_generator import generate_spec as _generate_spec
from core.spec_schema import AgentSpec
from storage.db import get_db
from storage.models import Conversation, GeneratedAgent, Project, RunHistory, Spec
from templates.base import AgentConfig

UPLOADS_DIR = Path("uploads")

router = APIRouter()


def _unique_filename(directory: Path, filename: str) -> str:
    """Return the filename unchanged; existing files are silently overwritten."""
    return filename


# ---------------------------------------------------------------------------
# Request / response models (kept in routes.py for now; move to api/schemas.py
# once the number of models warrants it)
# ---------------------------------------------------------------------------


class CreateProjectRequest(BaseModel):
    name: str


class CreateProjectResponse(BaseModel):
    id: str
    name: str
    status: str


class MessageRequest(BaseModel):
    message: str
    uploaded_files: Optional[list[str]] = None


class MessageResponse(BaseModel):
    reply: str
    conversation_id: str
    ready_for_spec: bool
    missing_fields: list[str]
    question_type: Optional[str] = None
    suggested_answers: list[str] = []
    confidence_gaps: list[str] = []


class UploadResponse(BaseModel):
    path: str
    original_name: str


class ProjectStateResponse(BaseModel):
    project_id: str
    messages: list[dict[str, Any]]
    ready_for_spec: bool
    missing_fields: list[str]


class GenerateSpecResponse(BaseModel):
    spec_id: str
    spec_data: dict[str, Any]


class BuildResponse(BaseModel):
    agent_id: str
    template_id: str
    system_prompt: str
    tools: list[dict[str, Any]]
    few_shot_examples: list[dict[str, Any]]
    metadata: dict[str, Any]


class AgentConfigResponse(BaseModel):
    agent_id: str
    system_prompt: str
    tools: list[dict[str, Any]]
    few_shot_examples: list[dict[str, Any]]
    metadata: dict[str, Any]


class ProjectListItem(BaseModel):
    id: str
    name: str
    created_at: str
    status: str


class UpdateProjectRequest(BaseModel):
    name: str


class RunHistorySummary(BaseModel):
    id: str
    created_at: str
    file_count: int
    ok_count: int
    review_count: int
    error_count: int
    duration_seconds: float


class AgentSummaryResponse(BaseModel):
    agent_name: str
    task_type: str
    problem_summary: str
    template_id: str
    built_at: str
    input_types: list[str]
    output_description: str
    decision_logic: list[str]
    tools: list[str]
    total_runs: int
    total_files_processed: int
    last_run_at: Optional[str]
    ok_rate: Optional[float]


class EditAgentRequest(BaseModel):
    change_description: str


class EditAgentResponse(BaseModel):
    agent_id: str
    template_id: str
    system_prompt: str
    tools: list[dict[str, Any]]
    few_shot_examples: list[dict[str, Any]]
    metadata: dict[str, Any]
    spec_version: int


class RunSheetsResponse(BaseModel):
    rows_written: int
    spreadsheet_id: str
    sheet_name: str
    ok_count: int
    review_count: int
    error_count: int
    spreadsheet_url: str


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _to_field_header(key: str) -> str:
    return key.replace("_", " ").title()


def _collect_field_keys(
    results: list,
    preferred_order: Optional[list[str]] = None,
) -> list[str]:
    """Return unique extracted-field keys, preferred_order fields first, then first-appearance."""
    keys: list[str] = []
    seen: set[str] = set()

    if preferred_order:
        for pf in preferred_order:
            norm = pf.lower().replace(" ", "_")
            if norm not in seen and norm != "filename":
                keys.append(norm)
                seen.add(norm)

    for result in results:
        for key in result.extracted_fields:
            normalised = key.lower().replace(" ", "_")
            if (normalised not in seen
                    and normalised != "_extraction_notes"
                    and normalised != "filename"):
                keys.append(key)
                seen.add(normalised)
    return keys


def _get_sheets_connector(request: Request) -> GoogleSheetsConnector:
    """Return the app-level GoogleSheetsConnector or raise 503."""
    connector = getattr(request.app.state, "sheets_connector", None)
    if connector is None:
        raise HTTPException(
            status_code=503,
            detail="Google Sheets is not configured. POST /sheets/auth to authorize.",
        )
    return connector


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/projects",
    response_model=CreateProjectResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new project",
)
def create_project(
    body: CreateProjectRequest,
    db: Session = Depends(get_db),
) -> CreateProjectResponse:
    """Create a new firm project and return its ID."""
    project = Project(name=body.name)
    db.add(project)
    db.commit()
    db.refresh(project)
    return CreateProjectResponse(id=project.id, name=project.name, status=project.status)


@router.get(
    "/projects",
    response_model=list[ProjectListItem],
    summary="List all projects with derived status",
)
def list_projects(db: Session = Depends(get_db)) -> list[ProjectListItem]:
    """
    Return all projects ordered newest-first, with a status string derived from
    the presence of child records: 'Agent built' > 'Spec ready' > 'Discovery'.
    """
    projects = db.query(Project).order_by(Project.created_at.desc()).all()
    result: list[ProjectListItem] = []
    for p in projects:
        has_agent = (
            db.query(GeneratedAgent)
            .filter(GeneratedAgent.project_id == p.id)
            .first()
        ) is not None
        has_spec = (
            db.query(Spec)
            .filter(Spec.project_id == p.id)
            .first()
        ) is not None
        if has_agent:
            derived_status = "Agent built"
        elif has_spec:
            derived_status = "Spec ready"
        else:
            derived_status = "Discovery"
        result.append(
            ProjectListItem(
                id=p.id,
                name=p.name,
                created_at=p.created_at.isoformat(),
                status=derived_status,
            )
        )
    return result


@router.patch(
    "/projects/{project_id}",
    summary="Update a project's name",
)
def update_project(
    project_id: str,
    body: UpdateProjectRequest,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Rename a project. Returns the updated id and name."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    project.name = body.name.strip() or project.name
    db.commit()
    return {"id": project.id, "name": project.name}


@router.delete(
    "/projects/{project_id}",
    status_code=204,
    summary="Delete a project and all its associated data",
)
def delete_project(
    project_id: str,
    db: Session = Depends(get_db),
) -> None:
    """Permanently delete a project. Cascade deletes all related records."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    db.delete(project)
    db.commit()


@router.get(
    "/projects/{project_id}/state",
    response_model=ProjectStateResponse,
    summary="Get current conversation state for a project",
)
def get_project_state(
    project_id: str,
    db: Session = Depends(get_db),
) -> ProjectStateResponse:
    """
    Return the message history and discovery state for a project.

    Used by the frontend on page load to restore a previous session without
    making the user re-enter the project ID. Returns an empty-messages response
    (not 404) when the project exists but no conversation has started yet, so
    the caller can distinguish "project not found" from "no messages yet."
    """
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    conversation = (
        db.query(Conversation).filter(Conversation.project_id == project_id).first()
    )
    if conversation is None or not conversation.discovery_state:
        empty = DiscoveryState()
        return ProjectStateResponse(
            project_id=project_id,
            messages=conversation.messages if conversation else [],
            ready_for_spec=False,
            missing_fields=empty.missing_fields(),
        )

    state = DiscoveryState.model_validate(conversation.discovery_state)
    return ProjectStateResponse(
        project_id=project_id,
        messages=conversation.messages,
        ready_for_spec=state.is_complete(),
        missing_fields=state.missing_fields(),
    )


@router.post(
    "/projects/{project_id}/messages",
    response_model=MessageResponse,
    summary="Send a discovery conversation turn",
)
def send_message(
    project_id: str,
    body: MessageRequest,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """
    Accept one user message in the discovery conversation and return Klever's reply.

    Loads the project's existing Conversation (or creates one), calls the discovery
    agent, then persists the updated message history and DiscoveryState.
    """
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    conversation = (
        db.query(Conversation).filter(Conversation.project_id == project_id).first()
    )
    if conversation is None:
        conversation = Conversation(project_id=project_id, messages=[], discovery_state=None)
        db.add(conversation)
        db.flush()  # get the id without committing

    # Restore state from DB, defaulting to empty state for new conversations.
    current_state = (
        DiscoveryState.model_validate(conversation.discovery_state)
        if conversation.discovery_state
        else DiscoveryState()
    )

    # Call the discovery agent — prior history excludes the new message.
    updated_state, reply, ready_for_spec, ui_metadata = process_message(
        conversation_history=conversation.messages,
        current_state=current_state,
        new_message=body.message,
        uploaded_files=body.uploaded_files,
    )

    # Persist the new turn and updated state.
    conversation.messages = [
        *conversation.messages,
        {"role": "user", "content": body.message},
        {"role": "assistant", "content": reply},
    ]
    conversation.discovery_state = updated_state.model_dump()
    db.commit()

    return MessageResponse(
        reply=reply,
        conversation_id=conversation.id,
        ready_for_spec=ready_for_spec,
        missing_fields=updated_state.missing_fields(),
        question_type=ui_metadata.get("question_type"),
        suggested_answers=ui_metadata.get("suggested_answers", []),
        confidence_gaps=ui_metadata.get("confidence_gaps", []),
    )


@router.post(
    "/projects/{project_id}/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a file for use in the discovery conversation",
)
async def upload_file(
    project_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> UploadResponse:
    """
    Accept a multipart file upload, save it to the uploads/ directory, and return
    the absolute path on disk. The caller then passes this path in uploaded_files
    when calling /messages so the discovery agent can read the actual content.
    """
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    UPLOADS_DIR.mkdir(exist_ok=True)

    original_name = file.filename or "upload"
    saved_name = _unique_filename(UPLOADS_DIR, original_name)
    saved_path = (UPLOADS_DIR / saved_name).resolve()

    content = await file.read()
    saved_path.write_bytes(content)

    return UploadResponse(path=str(saved_path), original_name=original_name)


@router.post(
    "/projects/{project_id}/spec",
    response_model=GenerateSpecResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate an AgentSpec from the discovery conversation",
)
def generate_spec(
    project_id: str,
    db: Session = Depends(get_db),
) -> GenerateSpecResponse:
    """
    Convert the project's completed DiscoveryState into a validated AgentSpec and
    persist it as a new versioned Spec record.

    Returns 400 if the discovery conversation hasn't started or is incomplete.
    """
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    conversation = (
        db.query(Conversation).filter(Conversation.project_id == project_id).first()
    )
    if conversation is None or not conversation.discovery_state:
        raise HTTPException(
            status_code=400,
            detail="Discovery hasn't started yet. Send at least one message first.",
        )

    current_state = DiscoveryState.model_validate(conversation.discovery_state)
    if not current_state.is_complete():
        missing = current_state.missing_fields()
        raise HTTPException(
            status_code=400,
            detail=f"Discovery isn't finished yet. Missing: {', '.join(missing)}",
        )

    agent_spec = _generate_spec(current_state)

    # Auto-name the project from the problem summary (best-effort; never crashes).
    try:
        new_name = _generate_project_name(agent_spec.problem_summary)
        if new_name:
            project.name = new_name
            db.add(project)
    except Exception:
        pass

    existing_versions = (
        db.query(Spec.version)
        .filter(Spec.project_id == project_id)
        .order_by(Spec.version.desc())
        .first()
    )
    next_version = (existing_versions[0] + 1) if existing_versions else 1

    spec = Spec(
        project_id=project_id,
        spec_data=agent_spec.model_dump(),
        version=next_version,
    )
    db.add(spec)
    db.commit()
    db.refresh(spec)

    return GenerateSpecResponse(spec_id=spec.id, spec_data=spec.spec_data)


@router.post(
    "/projects/{project_id}/build",
    response_model=BuildResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Build an agent from the latest spec",
)
def build_agent(
    project_id: str,
    db: Session = Depends(get_db),
) -> BuildResponse:
    """
    Run the Builder against the project's latest AgentSpec.

    Builder and template dispatch are not yet wired up; returns a placeholder.
    """
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    latest_spec = (
        db.query(Spec)
        .filter(Spec.project_id == project_id)
        .order_by(Spec.version.desc())
        .first()
    )
    if latest_spec is None:
        raise HTTPException(status_code=400, detail="No spec found. Generate a spec first.")

    spec = AgentSpec.model_validate(latest_spec.spec_data)

    try:
        agent_config = Builder().build(spec)
    except NotImplementedError:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Task type '{spec.task_type}' is recognised but its template is not yet "
                "implemented. Only 'extract_fill' is currently supported."
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    agent = GeneratedAgent(
        project_id=project_id,
        spec_id=latest_spec.id,
        template_id=agent_config.metadata.get("template_id", spec.task_type),
        agent_config=agent_config.model_dump(),
    )
    db.add(agent)
    project.status = "ready"
    db.commit()
    db.refresh(agent)

    cfg = agent.agent_config
    return BuildResponse(
        agent_id=agent.id,
        template_id=agent.template_id,
        system_prompt=cfg.get("system_prompt", ""),
        tools=cfg.get("tools", []),
        few_shot_examples=cfg.get("few_shot_examples", []),
        metadata=cfg.get("metadata", {}),
    )


@router.get(
    "/projects/{project_id}/agent",
    response_model=AgentConfigResponse,
    summary="Fetch the latest generated agent config",
)
def get_agent(
    project_id: str,
    db: Session = Depends(get_db),
) -> AgentConfigResponse:
    """Return the most recently built agent configuration for a project."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    agent = (
        db.query(GeneratedAgent)
        .filter(GeneratedAgent.project_id == project_id)
        .order_by(GeneratedAgent.created_at.desc())
        .first()
    )
    if agent is None:
        raise HTTPException(status_code=404, detail="No built agent found for this project.")

    cfg = agent.agent_config
    return AgentConfigResponse(
        agent_id=agent.id,
        system_prompt=cfg.get("system_prompt", ""),
        tools=cfg.get("tools", []),
        few_shot_examples=cfg.get("few_shot_examples", []),
        metadata=cfg.get("metadata", {}),
    )


# ---------------------------------------------------------------------------
# GET /projects/{id}/agent/summary
# ---------------------------------------------------------------------------


def _file_type_label(file_type: str) -> str:
    """Map a MIME type or free-string file_type to a human-readable label."""
    _MAP = {
        "application/pdf": "PDF",
        "text/plain": "Text file",
        "text/csv": "CSV",
        "application/json": "JSON",
        "image/png": "PNG image",
        "image/jpeg": "JPEG image",
        "image/jpg": "JPEG image",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word document",
        "application/msword": "Word document",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "Excel file",
        "application/vnd.ms-excel": "Excel file",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PowerPoint file",
        "any": "Any file",
    }
    return _MAP.get(file_type.lower(), file_type)


@router.get(
    "/projects/{project_id}/agent/summary",
    response_model=AgentSummaryResponse,
    summary="Human-readable summary of the built agent and its performance",
)
def get_agent_summary(
    project_id: str,
    db: Session = Depends(get_db),
) -> AgentSummaryResponse:
    """
    Return a structured, readable summary of the project's built agent —
    derived from the project name, latest spec, latest GeneratedAgent, and
    all RunHistory records for this project.
    """
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    agent = (
        db.query(GeneratedAgent)
        .filter(GeneratedAgent.project_id == project_id)
        .order_by(GeneratedAgent.created_at.desc())
        .first()
    )
    if agent is None:
        raise HTTPException(status_code=404, detail="No built agent found for this project.")

    spec_row = (
        db.query(Spec)
        .filter(Spec.project_id == project_id)
        .order_by(Spec.version.desc())
        .first()
    )
    spec_data: dict = spec_row.spec_data if spec_row else {}

    # Run statistics
    runs = (
        db.query(RunHistory)
        .filter(RunHistory.project_id == project_id)
        .all()
    )
    total_runs = len(runs)
    total_files = sum(r.file_count for r in runs)
    last_run = max(runs, key=lambda r: r.created_at) if runs else None
    last_run_at = last_run.created_at.isoformat() if last_run else None
    if total_files > 0:
        ok_rate = round(sum(r.ok_count for r in runs) / total_files, 4)
    else:
        ok_rate = None

    # Derived fields from spec
    inputs = spec_data.get("inputs", [])
    input_types = []
    for inp in inputs:
        file_type_str = inp.get("file_type", "")
        for ft in file_type_str.split(","):
            ft = ft.strip()
            if ft:
                label = _file_type_label(ft)
                if label not in input_types:
                    input_types.append(label)
    outputs = spec_data.get("outputs", [])
    output_description = outputs[0]["description"] if outputs else ""

    # Tool names only
    cfg = agent.agent_config
    tools = [t.get("name", "") for t in cfg.get("tools", [])]

    return AgentSummaryResponse(
        agent_name=project.name,
        task_type=spec_data.get("task_type", agent.template_id),
        problem_summary=spec_data.get("problem_summary", ""),
        template_id=agent.template_id,
        built_at=agent.created_at.isoformat(),
        input_types=input_types,
        output_description=output_description,
        decision_logic=spec_data.get("decision_logic", []),
        tools=tools,
        total_runs=total_runs,
        total_files_processed=total_files,
        last_run_at=last_run_at,
        ok_rate=ok_rate,
    )


# ---------------------------------------------------------------------------
# POST /projects/{id}/edit
# ---------------------------------------------------------------------------


def _call_claude_for_spec_update(
    spec_json: str,
    change_description: str,
    *,
    _client: Optional[anthropic.Anthropic] = None,
) -> str:
    """Ask Claude to return an updated AgentSpec JSON for the given change. Returns raw text."""
    client = _client or anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    prompt = (
        "You are updating an existing AI agent specification. "
        f"Here is the current spec as JSON:\n{spec_json}\n\n"
        f"The user wants to make the following change: {change_description}\n\n"
        "Return ONLY a valid JSON object representing the complete updated AgentSpec. "
        "Change only what is described. Do not add fields, remove fields, or change "
        "anything not mentioned. Return raw JSON with no explanation or markdown."
    )
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text if response.content else ""


@router.post(
    "/projects/{project_id}/edit",
    response_model=EditAgentResponse,
    summary="Edit the agent spec with a plain-English change description",
)
def edit_agent(
    project_id: str,
    body: EditAgentRequest,
    db: Session = Depends(get_db),
) -> EditAgentResponse:
    """
    Apply a plain-English change to the project's latest AgentSpec, rebuild the agent,
    and save the result as a new versioned Spec + GeneratedAgent record.
    """
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    latest_spec = (
        db.query(Spec)
        .filter(Spec.project_id == project_id)
        .order_by(Spec.version.desc())
        .first()
    )
    if latest_spec is None:
        raise HTTPException(status_code=400, detail="No spec found. Generate a spec first.")

    existing_agent = (
        db.query(GeneratedAgent)
        .filter(GeneratedAgent.project_id == project_id)
        .order_by(GeneratedAgent.created_at.desc())
        .first()
    )
    if existing_agent is None:
        raise HTTPException(status_code=400, detail="No built agent found. Build the agent first.")

    spec_json = json.dumps(latest_spec.spec_data, indent=2)
    try:
        raw = _call_claude_for_spec_update(spec_json, body.change_description)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Anthropic API call failed: {exc}")

    updated_spec_dict = _parse_json_response(raw)
    if updated_spec_dict is None:
        raise HTTPException(
            status_code=400,
            detail=f"Could not parse updated spec from Claude response. Preview: {raw[:200]!r}",
        )

    try:
        updated_spec = AgentSpec.model_validate(updated_spec_dict)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Updated spec failed validation: {exc}")

    next_version = latest_spec.version + 1
    new_spec_row = Spec(
        project_id=project_id,
        spec_data=updated_spec.model_dump(),
        version=next_version,
    )
    db.add(new_spec_row)
    db.flush()

    try:
        agent_config = Builder().build(updated_spec)
    except (NotImplementedError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    new_agent = GeneratedAgent(
        project_id=project_id,
        spec_id=new_spec_row.id,
        template_id=agent_config.metadata.get("template_id", updated_spec.task_type),
        agent_config=agent_config.model_dump(),
    )
    db.add(new_agent)
    db.commit()
    db.refresh(new_agent)

    cfg = new_agent.agent_config
    return EditAgentResponse(
        agent_id=new_agent.id,
        template_id=new_agent.template_id,
        system_prompt=cfg.get("system_prompt", ""),
        tools=cfg.get("tools", []),
        few_shot_examples=cfg.get("few_shot_examples", []),
        metadata=cfg.get("metadata", {}),
        spec_version=next_version,
    )


# ---------------------------------------------------------------------------
# Run helpers
# ---------------------------------------------------------------------------


def _load_agent_and_spec(
    project_id: str, db: Session
) -> tuple[AgentConfig, AgentSpec]:
    """Load the latest built AgentConfig and AgentSpec for a project, or raise 4xx."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    agent_row = (
        db.query(GeneratedAgent)
        .filter(GeneratedAgent.project_id == project_id)
        .order_by(GeneratedAgent.created_at.desc())
        .first()
    )
    if agent_row is None:
        raise HTTPException(
            status_code=400,
            detail="No built agent found. Build the agent first.",
        )

    spec_row = (
        db.query(Spec)
        .filter(Spec.project_id == project_id)
        .order_by(Spec.version.desc())
        .first()
    )

    config = AgentConfig.model_validate(agent_row.agent_config)
    spec = AgentSpec.model_validate(spec_row.spec_data)
    return config, spec


async def _save_uploads(files: List[UploadFile]) -> list[str]:
    """Save uploaded files to uploads/ with original names and return their absolute paths."""
    UPLOADS_DIR.mkdir(exist_ok=True)
    saved_paths: list[str] = []
    for upload in files:
        original_name = upload.filename or "upload"
        saved_name = _unique_filename(UPLOADS_DIR, original_name)
        saved_path = (UPLOADS_DIR / saved_name).resolve()
        content = await upload.read()
        saved_path.write_bytes(content)
        saved_paths.append(str(saved_path))
    return saved_paths


# ---------------------------------------------------------------------------
# POST /projects/{id}/run
# ---------------------------------------------------------------------------


@router.post(
    "/projects/{project_id}/run",
    summary="Run the built agent against uploaded files",
)
async def run_agent(
    project_id: str,
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> list[dict]:
    """
    Upload one or more files, run the project's built agent against each, and
    return a list of FileResult objects (one per file).
    """
    if not files or all(f.filename == "" for f in files):
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    config, spec = _load_agent_and_spec(project_id, db)
    saved_paths = await _save_uploads(files)

    sandbox = Sandbox()
    results = []
    async for result in sandbox.run_on_files(config, saved_paths, spec):
        results.append(result)
    return [r.model_dump() for r in results]


# ---------------------------------------------------------------------------
# POST /projects/{id}/run/csv
# ---------------------------------------------------------------------------


@router.post(
    "/projects/{project_id}/run/csv",
    summary="Run the built agent and return results as a CSV download",
)
async def run_agent_csv(
    project_id: str,
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> Response:
    """
    Same as /run but returns a downloadable CSV file instead of JSON.

    Columns: Filename, [invoice fields], Review Flag, Error
    """
    if not files or all(f.filename == "" for f in files):
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    config, spec = _load_agent_and_spec(project_id, db)
    saved_paths = await _save_uploads(files)

    sandbox = Sandbox()
    results = []
    async for result in sandbox.run_on_files(config, saved_paths, spec):
        results.append(result)

    field_keys = _collect_field_keys(
        results, preferred_order=spec.expected_output_fields or None
    )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["Filename"] + [_to_field_header(k) for k in field_keys] + ["Review Flag", "Error"]
    )

    for result in results:
        if result.status == "error":
            field_values = [""] * len(field_keys)
        else:
            field_values = [
                str(result.extracted_fields.get(key, "")) for key in field_keys
            ]
        writer.writerow(
            [result.filename]
            + field_values
            + [result.review_flag, result.error_message or ""]
        )

    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=klever_results.csv"},
    )


# ---------------------------------------------------------------------------
# POST /projects/{id}/run/pdf
# ---------------------------------------------------------------------------


@router.post(
    "/projects/{project_id}/run/pdf",
    summary="Run the built agent and return results as a PDF report",
)
async def run_agent_pdf(
    project_id: str,
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> Response:
    """Same as /run but returns a downloadable, sectioned PDF report."""
    import time as _time
    from datetime import datetime as _dt

    from core.pdf_report import build_report

    if not files or all(f.filename == "" for f in files):
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    config, spec = _load_agent_and_spec(project_id, db)
    saved_paths = await _save_uploads(files)

    start = _time.monotonic()
    sandbox = Sandbox()
    all_results: list[FileResult] = []
    ok = review = error_count = 0
    async for result in sandbox.run_on_files(config, saved_paths, spec):
        if result.status == "ok":
            ok += 1
        elif result.status.startswith("review"):
            review += 1
        else:
            error_count += 1
        all_results.append(result)

    duration = round(_time.monotonic() - start, 2)
    total = len(all_results)

    agent_name = spec.problem_summary[:80] if spec.problem_summary else "Agent Report"
    meta = {
        "agent_name": agent_name,
        "run_date": _dt.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "ok": ok,
        "review": review,
        "error": error_count,
        "total": total,
    }
    pdf_bytes = build_report(all_results, spec, meta)

    try:
        run = RunHistory(
            project_id=project_id,
            file_count=total,
            ok_count=ok,
            review_count=review,
            error_count=error_count,
            results=[r.model_dump() for r in all_results],
            duration_seconds=duration,
        )
        db.add(run)
        db.commit()
    except Exception:
        _logger.exception("Failed to save run history for project %s", project_id)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=klever_results.pdf"},
    )


# ---------------------------------------------------------------------------
# POST /projects/{id}/run/stream
# ---------------------------------------------------------------------------


@router.post(
    "/projects/{project_id}/run/stream",
    summary="Run the built agent against uploaded files, streaming results via SSE",
)
async def run_agent_stream(
    request: Request,
    project_id: str,
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """
    Upload files and stream FileResult events as Server-Sent Events.

    Each event is: data: {FileResult JSON}\\n\\n
    Final event: data: {"event": "done", "total": N, "ok": X, "review": Y, "error": Z}\\n\\n
    """
    if not files or all(f.filename == "" for f in files):
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    # Validate before starting stream so HTTP 4xx can still be returned.
    config, spec = _load_agent_and_spec(project_id, db)
    saved_paths = await _save_uploads(files)
    total = len(saved_paths)
    concurrency_limit = getattr(request.app.state, "concurrency_limit", _CONCURRENCY_LIMIT)

    async def _generate():
        start = time.monotonic()
        sandbox = Sandbox()
        all_results = []
        ok = review = error_count = 0
        async for result in sandbox.run_on_files(
            config, saved_paths, spec, concurrency_limit=concurrency_limit
        ):
            if result.status == "ok":
                ok += 1
            elif result.status.startswith("review"):
                review += 1
            else:
                error_count += 1
            all_results.append(result)
            yield f"data: {result.model_dump_json()}\n\n".encode()

        done = json.dumps(
            {"event": "done", "total": total, "ok": ok, "review": review, "error": error_count}
        )
        yield f"data: {done}\n\n".encode()

        # Persist run history after streaming completes
        duration = round(time.monotonic() - start, 2)
        try:
            run = RunHistory(
                project_id=project_id,
                file_count=total,
                ok_count=ok,
                review_count=review,
                error_count=error_count,
                results=[r.model_dump() for r in all_results],
                duration_seconds=duration,
            )
            db.add(run)
            db.commit()
        except Exception:
            _logger.exception("Failed to save run history for project %s", project_id)

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# GET /projects/{id}/runs
# ---------------------------------------------------------------------------


@router.get(
    "/projects/{project_id}/runs",
    response_model=list[RunHistorySummary],
    summary="List past runs for a project",
)
def list_run_history(
    project_id: str,
    db: Session = Depends(get_db),
) -> list[RunHistorySummary]:
    """Return up to 10 past run summaries for a project, newest first."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    runs = (
        db.query(RunHistory)
        .filter(RunHistory.project_id == project_id)
        .order_by(RunHistory.created_at.desc())
        .limit(10)
        .all()
    )
    return [
        RunHistorySummary(
            id=r.id,
            created_at=r.created_at.isoformat(),
            file_count=r.file_count,
            ok_count=r.ok_count,
            review_count=r.review_count,
            error_count=r.error_count,
            duration_seconds=r.duration_seconds,
        )
        for r in runs
    ]


# ---------------------------------------------------------------------------
# GET /projects/{id}/runs/{run_id}/csv
# ---------------------------------------------------------------------------


@router.get(
    "/projects/{project_id}/runs/{run_id}/csv",
    summary="Download CSV for a specific past run",
)
def get_run_csv(
    project_id: str,
    run_id: str,
    db: Session = Depends(get_db),
) -> Response:
    """Re-generate a CSV from the stored FileResult data of a past run."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    run = db.get(RunHistory, run_id)
    if run is None or run.project_id != project_id:
        raise HTTPException(status_code=404, detail="Run not found.")

    # Load latest spec so preferred_order honours expected_output_fields (Task 4).
    spec_row = (
        db.query(Spec)
        .filter(Spec.project_id == project_id)
        .order_by(Spec.version.desc())
        .first()
    )
    preferred_order: Optional[list[str]] = None
    if spec_row:
        _spec = AgentSpec.model_validate(spec_row.spec_data)
        preferred_order = _spec.expected_output_fields or None

    rebuilt = [FileResult.model_validate(r) for r in run.results]
    field_keys = _collect_field_keys(rebuilt, preferred_order=preferred_order)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["Filename"] + [_to_field_header(k) for k in field_keys] + ["Review Flag", "Error"]
    )

    for result in run.results:
        if result.get("status") == "error":
            field_values = [""] * len(field_keys)
        else:
            field_values = [
                str((result.get("extracted_fields") or {}).get(key, ""))
                for key in field_keys
            ]
        writer.writerow(
            [result.get("filename", "")]
            + field_values
            + [result.get("review_flag", ""), result.get("error_message") or ""]
        )

    filename = f"klever_run_{run_id[:8]}.csv"
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ---------------------------------------------------------------------------
# GET /projects/{id}/runs/{run_id}/pdf
# ---------------------------------------------------------------------------


@router.get(
    "/projects/{project_id}/runs/{run_id}/pdf",
    summary="Download PDF report for a specific past run",
)
def get_run_pdf(
    project_id: str,
    run_id: str,
    db: Session = Depends(get_db),
) -> Response:
    """Re-generate a PDF report from the stored FileResult data of a past run."""
    from core.pdf_report import build_report

    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    run = db.get(RunHistory, run_id)
    if run is None or run.project_id != project_id:
        raise HTTPException(status_code=404, detail="Run not found.")

    spec_row = (
        db.query(Spec)
        .filter(Spec.project_id == project_id)
        .order_by(Spec.version.desc())
        .first()
    )
    if spec_row:
        spec = AgentSpec.model_validate(spec_row.spec_data)
    else:
        spec = AgentSpec(
            task_type="extract_fill",
            problem_summary="",
            inputs=[],
            outputs=[],
            decision_logic=[],
        )

    results = [FileResult.model_validate(r) for r in run.results]
    agent_name = spec.problem_summary[:80] if spec.problem_summary else "Agent Report"
    run_date = run.created_at.strftime("%Y-%m-%d %H:%M UTC")

    meta = {
        "agent_name": agent_name,
        "run_date": run_date,
        "ok": run.ok_count,
        "review": run.review_count,
        "error": run.error_count,
        "total": run.file_count,
    }
    pdf_bytes = build_report(results, spec, meta)

    filename = f"klever_run_{run_id[:8]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ---------------------------------------------------------------------------
# GET /sheets/auth — start OAuth popup flow
# ---------------------------------------------------------------------------

_SHEETS_CALLBACK_PATH = "/api/v1/sheets/callback"


@router.get(
    "/sheets/auth",
    summary="Redirect the browser to Google OAuth sign-in",
    include_in_schema=False,
)
def auth_sheets(request: Request) -> RedirectResponse:
    """Generate the Google authorization URL and redirect the popup to it."""
    creds_file: str = getattr(request.app.state, "google_credentials_file", "google_credentials.json")

    if not Path(creds_file).exists():
        raise HTTPException(
            status_code=400,
            detail=f"Credentials file '{creds_file}' not found. "
                   "Set GOOGLE_CREDENTIALS_FILE to the path of your OAuth client JSON.",
        )

    redirect_uri = str(request.base_url).rstrip("/") + _SHEETS_CALLBACK_PATH
    try:
        auth_url = GoogleSheetsConnector.get_auth_url(creds_file, redirect_uri)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not build auth URL: {exc}")

    return RedirectResponse(auth_url, status_code=307)


# ---------------------------------------------------------------------------
# GET /sheets/callback — complete OAuth exchange
# ---------------------------------------------------------------------------

_CALLBACK_HTML = """<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Google Sheets — Klever</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         display: flex; align-items: center; justify-content: center;
         height: 100vh; margin: 0; background: #F1F5F9; color: #1E293B; }}
  .card {{ background: #fff; border-radius: 12px; padding: 40px 48px;
           text-align: center; box-shadow: 0 4px 16px rgba(0,0,0,.08); }}
  h2 {{ margin: 0 0 8px; font-size: 20px; }}
  p  {{ margin: 0; color: #64748B; font-size: 14px; }}
</style>
</head>
<body>
<div class="card">
  <h2>{heading}</h2>
  <p>{body}</p>
</div>
{script}
</body>
</html>"""


@router.get(
    "/sheets/callback",
    summary="Handle Google OAuth callback and complete token exchange",
    include_in_schema=False,
)
def sheets_callback(
    request: Request,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
) -> HTMLResponse:
    """Receive Google's redirect, exchange the code for a token, notify the opener."""
    if error:
        html = _CALLBACK_HTML.format(
            heading="Authorisation denied",
            body=f"Google returned an error: {error}. You can close this tab.",
            script="",
        )
        return HTMLResponse(html, status_code=400)

    if not code or not state:
        html = _CALLBACK_HTML.format(
            heading="Bad request",
            body="Missing code or state parameter.",
            script="",
        )
        return HTMLResponse(html, status_code=400)

    creds_file: str = getattr(request.app.state, "google_credentials_file", "google_credentials.json")
    token_file: str = getattr(request.app.state, "google_token_file", "google_token.json")

    try:
        connector = GoogleSheetsConnector.exchange_code(code, state, creds_file, token_file)
        request.app.state.sheets_connector = connector
        request.app.state.sheets_auth_complete = True
    except ValueError as exc:
        html = _CALLBACK_HTML.format(
            heading="Authorisation failed",
            body=str(exc),
            script="",
        )
        return HTMLResponse(html, status_code=400)
    except Exception as exc:
        html = _CALLBACK_HTML.format(
            heading="Authorisation failed",
            body=f"Token exchange error: {exc}",
            script="",
        )
        return HTMLResponse(html, status_code=500)

    html = _CALLBACK_HTML.format(
        heading="Google Sheets connected successfully!",
        body="You can close this tab.",
        script="",
    )
    return HTMLResponse(html)


# ---------------------------------------------------------------------------
# GET /sheets/status — lightweight connection check for polling
# ---------------------------------------------------------------------------


@router.get(
    "/sheets/status",
    summary="Check whether Google Sheets is connected",
)
def sheets_status(request: Request) -> dict[str, bool]:
    connected = getattr(request.app.state, "sheets_connector", None) is not None
    return {"connected": connected}


# ---------------------------------------------------------------------------
# GET /sheets/list
# ---------------------------------------------------------------------------


@router.get(
    "/sheets/list",
    summary="List Google Sheets the user has access to",
)
def list_sheets(request: Request) -> list[dict[str, str]]:
    """Return up to 20 Google Sheets from the user's Drive."""
    connector = _get_sheets_connector(request)
    return connector.list_sheets()


# ---------------------------------------------------------------------------
# GET /sheets/{spreadsheet_id}/headers
# ---------------------------------------------------------------------------


@router.get(
    "/sheets/{spreadsheet_id}/headers",
    summary="Return the first-row headers of a Google Sheet tab",
)
def get_sheet_headers(
    spreadsheet_id: str,
    request: Request,
    sheet_name: str = "Sheet1",
) -> list[str]:
    """Read the first row of the named tab and return its values."""
    connector = _get_sheets_connector(request)
    try:
        return connector.get_sheet_headers(spreadsheet_id, sheet_name)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Could not read sheet: {exc}")


# ---------------------------------------------------------------------------
# POST /projects/{id}/run/sheets
# ---------------------------------------------------------------------------


@router.post(
    "/projects/{project_id}/run/sheets",
    response_model=RunSheetsResponse,
    summary="Run the built agent and write results to a Google Sheet",
)
async def run_agent_to_sheets(
    project_id: str,
    request: Request,
    files: List[UploadFile] = File(...),
    spreadsheet_id: str = Form(...),
    sheet_name: str = Form("Sheet1"),
    also_download_csv: bool = Form(False),
    db: Session = Depends(get_db),
) -> RunSheetsResponse:
    """Run the agent against uploaded files and append results to a Google Sheet.

    Calls ensure_headers() before appending so a fresh sheet gets column names.
    Saves a RunHistory record identical to the streaming run endpoint.
    """
    connector = _get_sheets_connector(request)

    if not files or all(f.filename == "" for f in files):
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    config, spec = _load_agent_and_spec(project_id, db)
    saved_paths = await _save_uploads(files)
    total = len(saved_paths)
    concurrency_limit = getattr(request.app.state, "concurrency_limit", _CONCURRENCY_LIMIT)

    import time as _time
    start = _time.monotonic()

    sandbox = Sandbox()
    all_results: list[FileResult] = []
    ok = review = error_count = 0
    async for result in sandbox.run_on_files(
        config, saved_paths, spec, concurrency_limit=concurrency_limit
    ):
        if result.status == "ok":
            ok += 1
        elif result.status.startswith("review"):
            review += 1
        else:
            error_count += 1
        all_results.append(result)

    duration = round(_time.monotonic() - start, 2)

    # Build header + data rows using same field-key logic as CSV export
    field_keys = _collect_field_keys(
        all_results, preferred_order=spec.expected_output_fields or None
    )
    headers = ["Filename"] + [_to_field_header(k) for k in field_keys] + ["Review Flag", "Error"]
    rows: list[list] = []
    for result in all_results:
        if result.status == "error":
            field_values: list[str] = [""] * len(field_keys)
        else:
            field_values = [
                str(result.extracted_fields.get(k, "")) for k in field_keys
            ]
        rows.append(
            [result.filename]
            + field_values
            + [result.review_flag, result.error_message or ""]
        )

    try:
        connector.ensure_headers(spreadsheet_id, headers, sheet_name)
        rows_written = connector.append_rows(spreadsheet_id, rows, sheet_name)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to write to Google Sheet: {exc}"
        )

    # Persist run history
    try:
        run = RunHistory(
            project_id=project_id,
            file_count=total,
            ok_count=ok,
            review_count=review,
            error_count=error_count,
            results=[r.model_dump() for r in all_results],
            duration_seconds=duration,
        )
        db.add(run)
        db.commit()
    except Exception:
        _logger.exception("Failed to save run history for project %s", project_id)

    return RunSheetsResponse(
        rows_written=rows_written,
        spreadsheet_id=spreadsheet_id,
        sheet_name=sheet_name,
        ok_count=ok,
        review_count=review,
        error_count=error_count,
        spreadsheet_url=f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}",
    )
