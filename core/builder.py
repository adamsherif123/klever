"""
Builder: selects the right Template for a given AgentSpec and produces an AgentConfig.

Stub — template registry and dispatch logic to be wired up in a future session.
"""

from __future__ import annotations

from typing import Optional

from core.spec_schema import AgentSpec
from templates.base import AgentConfig, Template
from templates.classify_route import ClassifyRouteTemplate
from templates.extract_fill import ExtractFillTemplate
from templates.multistep_workflow import MultistepWorkflowTemplate
from templates.summarize import SummarizeTemplate

# Registry is an ordered list; the builder tries templates in this order.
TEMPLATE_REGISTRY: list[Template] = [
    ExtractFillTemplate(),
    ClassifyRouteTemplate(),
    SummarizeTemplate(),
    MultistepWorkflowTemplate(),
]


class Builder:
    """Selects a template and builds an AgentConfig from an AgentSpec."""

    def __init__(self, registry: Optional[list[Template]] = None) -> None:
        self._registry = registry if registry is not None else TEMPLATE_REGISTRY

    def build(self, spec: AgentSpec) -> AgentConfig:
        """
        Find the first compatible template and produce an AgentConfig.

        Raises:
            ValueError — no registered template can handle the spec.
            NotImplementedError — the selected template's build() is not yet implemented.
        """
        for template in self._registry:
            try:
                ok, errors = template.validate(spec)
            except NotImplementedError:
                continue
            if ok:
                return template.build(spec)

        raise ValueError(
            f"No template found for task_type='{spec.task_type}'. "
            f"Register a new template or update an existing template's applicable_task_types."
        )
