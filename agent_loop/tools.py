from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

_TYPE_MAP: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _schema_for_annotation(annotation: Any) -> dict[str, Any]:
    origin = getattr(annotation, "__origin__", None)
    if origin in _TYPE_MAP:
        return {"type": _TYPE_MAP[origin]}
    return {"type": _TYPE_MAP.get(annotation, "string")}


@dataclass(frozen=True)
class Tool:
    """Callable tool with auto-generated JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def execute(self, arguments: dict[str, Any]) -> str:
        try:
            result = self.fn(**arguments)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result, default=str)
        except TypeError:
            return str(result)

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }

    def to_gemini_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Turn a typed Python function into an agent Tool."""

    def decorator(func: Callable[..., Any]) -> Tool:
        sig = inspect.signature(func)
        try:
            hints = get_type_hints(func)
        except Exception:  # noqa: BLE001
            hints = {}

        properties: dict[str, Any] = {}
        required: list[str] = []

        for param_name, param in sig.parameters.items():
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            properties[param_name] = _schema_for_annotation(
                hints.get(param_name, str)
            )
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
            "required": required,
        }

        doc = (description or inspect.getdoc(func) or f"Run {func.__name__}").strip()
        return Tool(
            name=name or func.__name__,
            description=doc.splitlines()[0],
            parameters=schema,
            fn=func,
        )

    if fn is not None:
        return decorator(fn)
    return decorator
