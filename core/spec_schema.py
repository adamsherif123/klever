"""
AgentSpec: the central contract between the discovery agent and the builder.

This schema is versioned from day one. Any breaking change must bump `schema_version`
and provide a migration path. All fields have docstrings because future contributors
will read this to understand what the discovery agent is expected to elicit.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


CURRENT_SCHEMA_VERSION = "1.0"


class IOSpec(BaseModel):
    """Describes a single input or output artifact for the agent."""

    name: str = Field(
        ...,
        description="Short identifier for this artifact (e.g. 'invoice_pdf', 'extracted_table').",
    )
    file_type: str = Field(
        ...,
        description=(
            "Format or MIME type of the artifact "
            "(e.g. 'application/pdf', 'text/csv', 'application/json', 'image/png'). "
            "Use 'text/plain' for unstructured text and 'any' when the type is unknown."
        ),
    )
    description: str = Field(
        ...,
        description="Human-readable explanation of what this artifact contains and its role.",
    )
    example_reference: Optional[str] = Field(
        default=None,
        description=(
            "Optional pointer to a concrete example — a filename, S3 key, or inline snippet. "
            "Used by the builder to construct few-shot examples."
        ),
    )


class ToolRequirement(BaseModel):
    """A tool or external integration the agent will need at runtime."""

    name: str = Field(
        ...,
        description="Canonical name for this tool (e.g. 'pdf_reader', 'crm_api', 'sql_query').",
    )
    description: str = Field(
        ...,
        description="What the tool does and when the agent should call it.",
    )
    type: str = Field(
        ...,
        description=(
            "Broad category of the tool as a free string "
            "(e.g. 'file_reader', 'api', 'database', 'webhook', 'search'). "
            "Kept open-ended — connector types will expand over time."
        ),
    )


class AgentTestCase(BaseModel):
    """A single input/output example the agent should be able to reproduce."""

    input_description: str = Field(
        ...,
        description="Plain-language description of the test input (what document or data is provided).",
    )
    input_file_ref: Optional[str] = Field(
        default=None,
        description="Optional pointer to the actual input file (filename, path, or URL).",
    )
    expected_output_description: str = Field(
        ...,
        description="Plain-language description of what the agent should produce for this input.",
    )
    expected_output_data: Optional[dict] = Field(
        default=None,
        description=(
            "Optional structured ground-truth output as a JSON-serialisable dict. "
            "When present, the sandbox can run exact-match or schema-match assertions."
        ),
    )


class AgentSpec(BaseModel):
    """
    The complete specification for a generated agent.

    This is the authoritative handoff document from the discovery conversation to the
    builder. Every field here was elicited (or inferred) by the discovery agent and will
    be consumed by a Template's build() method to produce an AgentConfig.

    Treat any breaking change to this model as a schema migration: bump schema_version,
    write a migration function, and update the builder's version-dispatch logic.
    """

    schema_version: str = Field(
        default=CURRENT_SCHEMA_VERSION,
        description=(
            "Version of this spec schema. Follows semver (major.minor). "
            "The builder must reject specs whose major version it does not recognise."
        ),
    )
    task_type: str = Field(
        ...,
        description=(
            "Free-string identifier that maps to a Template (e.g. 'extract_fill', "
            "'classify_route', 'summarize'). Kept as a plain string — not an enum — "
            "so new task types can be added without a schema migration."
        ),
    )
    problem_summary: str = Field(
        ...,
        description=(
            "Plain-language description of the business problem the agent solves, "
            "written in the firm's own words. Becomes the opening paragraph of the "
            "agent's system prompt."
        ),
    )
    inputs: list[IOSpec] = Field(
        default_factory=list,
        description=(
            "Ordered list of artifacts the agent will receive at runtime. "
            "At least one input is required for all task types except pure generation tasks."
        ),
    )
    outputs: list[IOSpec] = Field(
        default_factory=list,
        description=(
            "Ordered list of artifacts the agent must produce. "
            "At least one output is required."
        ),
    )
    decision_logic: list[str] = Field(
        default_factory=list,
        description=(
            "Ordered list of rules or processing steps the agent must follow, "
            "in the sequence it should execute them. Each entry is a single, "
            "actionable instruction (e.g. 'Extract the vendor name from the header')."
        ),
    )
    tools_required: list[ToolRequirement] = Field(
        default_factory=list,
        description=(
            "Runtime tools the agent needs access to. The builder translates these "
            "into tool definitions in the AgentConfig. An empty list means the agent "
            "operates purely on its context window."
        ),
    )
    edge_cases: list[str] = Field(
        default_factory=list,
        description=(
            "Known failure modes or unusual inputs the agent must handle gracefully "
            "(e.g. 'Invoice may be in Spanish', 'Amount field may be missing')."
        ),
    )
    success_criteria: list[str] = Field(
        default_factory=list,
        description=(
            "Observable conditions that define a successful run "
            "(e.g. 'All line items extracted with correct amounts', "
            "'Output matches expected JSON schema'). Used by the sandbox to score runs."
        ),
    )
    test_cases: list[AgentTestCase] = Field(
        default_factory=list,
        description=(
            "Representative input/output pairs used to construct few-shot examples "
            "in the system prompt and to drive sandbox evaluation."
        ),
    )
    expected_output_fields: list[str] = Field(
        default_factory=list,
        description=(
            "Ordered list of JSON field names the agent must return on every successful run. "
            "When non-empty, the sandbox checks that all listed fields are present and non-null. "
            "Leave empty to skip field-presence validation (useful for variable-output agents)."
        ),
    )
