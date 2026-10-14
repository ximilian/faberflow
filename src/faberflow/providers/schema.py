"""JSON Schema in the closed, all-required form strict output needs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

# Validation keywords strict mode rejects; Pydantic still enforces them locally.
_UNSUPPORTED = frozenset(
    {
        "default",
        "title",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    }
)
_SCHEMA_MAPS = ("properties", "$defs", "definitions")
_SCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    return _close(model.model_json_schema())


def _close(node: dict[str, Any]) -> dict[str, Any]:
    closed: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED:
            continue
        if key in _SCHEMA_MAPS:
            closed[key] = {name: _close(s) for name, s in value.items()}
        elif key in _SCHEMA_LISTS:
            closed[key] = [_close(s) for s in value]
        elif key == "items" and isinstance(value, dict):
            closed[key] = _close(value)
        else:
            closed[key] = value
    if "properties" in closed:
        closed["required"] = list(closed["properties"])
        closed["additionalProperties"] = False
    return closed
