"""
Summarize template: digest and condense content into a structured summary.

Stub — to be implemented in a future session.
"""

from __future__ import annotations

from core.spec_schema import AgentSpec
from templates.base import AgentConfig, Template


class SummarizeTemplate(Template):
    """Reads input content and produces a structured summary or digest."""

    template_id = "summarize"
    applicable_task_types = [
        "summarize",
        "digest",
        "summarization",
        "report_generation",
    ]

    def validate(self, spec: AgentSpec) -> tuple[bool, list[str]]:
        raise NotImplementedError("SummarizeTemplate.validate() not yet implemented.")

    def build(self, spec: AgentSpec) -> AgentConfig:
        raise NotImplementedError("SummarizeTemplate.build() not yet implemented.")
