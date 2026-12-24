from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .tools import Tool


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ProviderResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[Tool],
    ) -> ProviderResponse: ...


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 60.0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail[:400]}") from exc


class OpenAIProvider:
    """Zero-dependency OpenAI Chat Completions adapter."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[Tool],
    ) -> ProviderResponse:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is not set.")

        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = [t.to_openai_schema() for t in tools]

        data = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        msg = data["choices"][0]["message"]
        calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            raw_args = tc["function"].get("arguments") or "{}"
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            calls.append(
                ToolCall(
                    id=tc.get("id", f"call_{idx}"),
                    name=tc["function"]["name"],
                    arguments=parsed,
                )
            )
        return ProviderResponse(
            content=msg.get("content") or "",
            tool_calls=calls,
            raw=data,
        )


class AnthropicProvider:
    """Zero-dependency Anthropic Messages adapter."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-latest",
        api_key: str | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.max_tokens = max_tokens

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[Tool],
    ) -> ProviderResponse:
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set.")

        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                system_parts.append(str(m.get("content", "")))
            elif role == "tool":
                converted.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.get("tool_call_id", "call_0"),
                                "content": str(m.get("content", "")),
                            }
                        ],
                    }
                )
            elif role == "assistant" and m.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m["tool_calls"]:
                    args = tc["function"]["arguments"]
                    if isinstance(args, str):
                        args = json.loads(args)
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["function"]["name"],
                            "input": args,
                        }
                    )
                converted.append({"role": "assistant", "content": blocks})
            else:
                converted.append({"role": role, "content": str(m.get("content", ""))})

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": converted,
        }
        if system_parts:
            payload["system"] = "\n".join(system_parts)
        if tools:
            payload["tools"] = [t.to_anthropic_schema() for t in tools]

        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            payload,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                texts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append(
                    ToolCall(
                        id=block["id"],
                        name=block["name"],
                        arguments=block.get("input", {}),
                    )
                )
        return ProviderResponse(content="\n".join(texts).strip(), tool_calls=calls, raw=data)


class GeminiProvider:
    """Zero-dependency Google Gemini generateContent adapter."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[Tool],
    ) -> ProviderResponse:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set.")

        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                system_parts.append(str(m.get("content", "")))
            elif role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": m.get("name", "tool"),
                                    "response": {"result": m.get("content", "")},
                                }
                            }
                        ],
                    }
                )
            elif role == "assistant" and m.get("tool_calls"):
                parts: list[dict[str, Any]] = []
                if m.get("content"):
                    parts.append({"text": m["content"]})
                for tc in m["tool_calls"]:
                    args = tc["function"]["arguments"]
                    if isinstance(args, str):
                        args = json.loads(args)
                    parts.append(
                        {"functionCall": {"name": tc["function"]["name"], "args": args}}
                    )
                contents.append({"role": "model", "parts": parts})
            else:
                g_role = "model" if role == "assistant" else "user"
                contents.append({"role": g_role, "parts": [{"text": str(m.get("content", ""))}]})

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [{"functionDeclarations": [t.to_gemini_schema() for t in tools]}]

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        data = _post_json(url, payload, headers={"Content-Type": "application/json"})
        parts = data["candidates"][0]["content"].get("parts", [])
        texts: list[str] = []
        calls: list[ToolCall] = []
        for idx, p in enumerate(parts):
            if "text" in p:
                texts.append(p["text"])
            elif "functionCall" in p:
                fc = p["functionCall"]
                calls.append(
                    ToolCall(
                        id=f"gemini_call_{idx}",
                        name=fc["name"],
                        arguments=fc.get("args", {}),
                    )
                )
        return ProviderResponse(content="\n".join(texts).strip(), tool_calls=calls, raw=data)


class MockProvider:
    """Deterministic scriptable provider for local demos and unit tests."""

    def __init__(self, script: list[ProviderResponse] | None = None) -> None:
        self.script = list(script or [])
        self.calls: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[Tool],
    ) -> ProviderResponse:
        self.calls.append(list(messages))
        if self.script:
            return self.script.pop(0)
        last = messages[-1].get("content", "") if messages else ""
        return ProviderResponse(content=f"[mock] completed: {last}")
