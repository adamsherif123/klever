"""
MultistepWorkflow template: orchestrates a multi-step, tool-using workflow.

Stub — to be implemented in a future session.
"""

from __future__ import annotations

from core.spec_schema import AgentSpec
from templates.base import AgentConfig, Template


class MultistepWorkflowTemplate(Template):
    """Executes a sequence of tool-using steps to complete a complex workflow."""

    template_id = "multistep_workflow"
    applicable_task_types = [
        "multistep_workflow",
        "workflow",
        "pipeline",
        "orchestration",
        "agentic_workflow",
    ]

    def validate(self, spec: AgentSpec) -> tuple[bool, list[str]]:
        raise NotImplementedError("MultistepWorkflowTemplate.validate() not yet implemented.")

    def build(self, spec: AgentSpec) -> AgentConfig:
        raise NotImplementedError("MultistepWorkflowTemplate.build() not yet implemented.")
