
"""
@file        subworkflow.py
@author      ParisNeo
@description Composite node that executes a saved sub-workflow as a single step.

A sub-workflow node wraps a saved workflow definition. Its declared input slots
override specific node param fields in the internal graph; its declared output
slots pull values from specific internal node output ports. This lets users
build a reusable prompt builder (or any reusable graph) once and drop it into
other workflows as a single node.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict

from .base import BaseWorkflowNode, NodeExecutionContext, NodeSpec

logger = logging.getLogger("OpenImageGen.nodes.subworkflow")

# A sub-workflow runs its inner graph inline. Without a ceiling, a
# self-referential (or mutually-referential) sub-workflow recurses until the
# interpreter raises RecursionError, burning a worker thread and its memory per
# run (CWE-674). Nesting is tracked per thread because generation executes on a
# thread pool; the cap bounds legitimate composition depth while stopping
# runaway recursion far below the interpreter's own limit.
_MAX_NESTING_DEPTH = 8
_nesting = threading.local()


def _current_depth() -> int:
    return getattr(_nesting, "depth", 0)


class SubWorkflowNode(BaseWorkflowNode):
    """Execute a saved workflow definition as a single reusable node."""

    def __init__(self, spec: NodeSpec, definition: Dict[str, Any], origin: str = "subworkflow") -> None:
        self.spec = spec
        self.spec.origin = origin
        self._definition = definition

    def execute(
        self,
        params: Dict[str, Any],
        inputs: Dict[str, Any],
        context: NodeExecutionContext,
    ) -> Dict[str, Any]:
        from ..workflow import (
            WorkflowDefinition,
            WorkflowValidationError,
            execute_subworkflow_graph,
        )

        depth = _current_depth()
        if depth >= _MAX_NESTING_DEPTH:
            raise ValueError(
                f"Sub-workflow nesting exceeds the maximum depth of "
                f"{_MAX_NESTING_DEPTH} (possible recursive definition in "
                f"'{self.spec.type}')."
            )

        inner = self._definition.get("definition") or {}
        if not inner.get("nodes"):
            raise ValueError(f"Sub-workflow '{self.spec.type}' has no nodes.")
        try:
            workflow = WorkflowDefinition(**inner)
        except Exception as error:  # pragma: no cover - defensive
            raise ValueError(f"Sub-workflow '{self.spec.type}' definition is invalid: {error}") from error

        overrides: Dict[str, Dict[str, Any]] = {}
        for mapping in self._definition.get("inputs") or []:
            node_id = mapping.get("node_id")
            slot = mapping.get("slot")
            field = mapping.get("field", "text")
            if not node_id or not slot:
                continue
            if slot in inputs:
                value = inputs[slot]
            elif slot in params:
                value = params[slot]
            else:
                value = mapping.get("default")
            if value is None:
                continue
            overrides.setdefault(node_id, {})[field] = value

        _nesting.depth = depth + 1
        try:
            values = execute_subworkflow_graph(
                workflow,
                input_overrides=overrides,
                report=context.report,
                is_cancelled=context.is_cancelled,
            )
        except WorkflowValidationError as error:
            raise ValueError(f"Sub-workflow '{self.spec.type}' failed: {error}") from error
        finally:
            _nesting.depth = depth

        result: Dict[str, Any] = {}
        for mapping in self._definition.get("outputs") or []:
            slot = mapping.get("slot")
            if not slot:
                continue
            node_id = mapping.get("node_id", "")
            port = mapping.get("port", "result")
            node_value = values.get(node_id) or {}
            if port in node_value:
                result[slot] = node_value[port]
            elif "result" in node_value:
                result[slot] = node_value["result"]
            elif node_value:
                result[slot] = next(iter(node_value.values()))
            else:
                result[slot] = None
        return result
