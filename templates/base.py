"""
Abstract Template interface and the AgentConfig output model.

Every template in the templates/ package must subclass Template and implement
validate() and build(). The builder selects a template by matching spec.task_type
against each template's applicable_task_types list.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from pydantic import BaseModel, Field

from core.spec_schema import AgentSpec


class ToolDefinition(BaseModel):
    """
    Anthropic-compatible tool definition.

    The `input_schema` follows the JSON Schema subset that the Anthropic API accepts.
    See: https://docs.anthropic.com/en/docs/tool-use
    """

    name: str = Field(..., description="Snake-case tool name used in tool_use blocks.")
    description: str = Field(
        ..., description="What the tool does; surfaces in the model's tool-selection reasoning."
    )
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []},
        description="JSON Schema object describing the tool's parameters.",
    )


class FewShotExample(BaseModel):
    """A single input/output demonstration prepended to the conversation context."""

    input: str = Field(..., description="The human turn for this example.")
    output: str = Field(..., description="The ideal assistant response for this example.")


class AgentConfig(BaseModel):
    """
    The fully-resolved configuration for a generated agent.

    This is what the builder persists and the sandbox/runtime consumes.
    It contains everything needed to initialise a Claude API call without
    any further reference to the original AgentSpec.
    """

    system_prompt: str = Field(
        ...,
        description="Complete system prompt, ready to pass as the `system` parameter to the API.",
    )
    tools: list[ToolDefinition] = Field(
        default_factory=list,
        description="Tool definitions to pass in the `tools` parameter.",
    )
    few_shot_examples: list[FewShotExample] = Field(
        default_factory=list,
        description=(
            "Demonstration pairs to prepend as alternating user/assistant messages. "
            "Ordered oldest-first."
        ),
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Provenance and routing metadata: template_id, task_type, schema_version, "
            "and any template-specific context the runtime may need."
        ),
    )


class Template(ABC):
    """
    Abstract base class for all Klever agent templates.

    Subclasses must set `template_id` and `applicable_task_types` as class attributes
    and implement both `validate()` and `build()`.

    Selection flow:
      1. Builder iterates registered templates.
      2. For each, calls validate(spec) — picks the first that returns (True, []).
      3. Calls build(spec) on the selected template to produce an AgentConfig.
    """

    template_id: str
    applicable_task_types: list[str]

    @abstractmethod
    def validate(self, spec: AgentSpec) -> tuple[bool, list[str]]:
        """
        Check whether this template can handle the given spec.

        Returns:
            (True, [])            — spec is valid for this template.
            (False, [str, ...])   — list of missing or problematic fields.

        Implementations should check both task_type compatibility and that the
        spec contains the minimum fields this template requires to produce a
        meaningful AgentConfig.
        """
        ...

    @abstractmethod
    def build(self, spec: AgentSpec) -> AgentConfig:
        """
        Construct a ready-to-use AgentConfig from the given spec.

        Raises:
            ValueError  — if validate(spec) would return False. Callers should
                          always validate first; build() may skip re-validation
                          for performance.
            NotImplementedError — in stub implementations.
        """
        ...
