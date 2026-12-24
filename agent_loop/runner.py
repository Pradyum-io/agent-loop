from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .providers import Provider, ProviderResponse
from .tools import Tool


@dataclass
class Step:
    index: int
    thought: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_output: str | None = None
    elapsed_ms: float = 0.0


@dataclass
class RunResult:
    output: str
    steps: list[Step] = field(default_factory=list)
    status: str = "completed"  # completed | max_steps
    total_ms: float = 0.0


class Agent:
    """Bounded, observable autonomous tool-calling loop."""

    def __init__(
        self,
        provider: Provider,
        tools: list[Tool] | None = None,
        *,
        system: str = "You are a concise, autonomous agent. Use tools when helpful and answer directly once solved.",
        max_steps: int = 8,
        max_retries: int = 2,
        retry_delay: float = 0.5,
        trace_path: str | Path | None = None,
        on_step: Callable[[Step], None] | None = None,
    ) -> None:
        self.provider = provider
        self.tools = {t.name: t for t in (tools or [])}
        self.system = system
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.trace_path = Path(trace_path) if trace_path else None
        self.on_step = on_step

    def _call_provider(self, messages: list[dict[str, Any]]) -> ProviderResponse:
        tool_list = list(self.tools.values())
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.provider.complete(messages, tool_list)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def _record_step(self, step: Step, steps: list[Step]) -> None:
        steps.append(step)
        if self.on_step:
            self.on_step(step)
        if self.trace_path:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(step)) + "\n")

    def run(self, task: str) -> RunResult:
        started = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": task},
        ]
        steps: list[Step] = []

        for idx in range(1, self.max_steps + 1):
            t0 = time.perf_counter()
            response = self._call_provider(messages)

            if not response.tool_calls:
                step = Step(
                    index=idx,
                    thought=response.content,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                )
                self._record_step(step, steps)
                return RunResult(
                    output=response.content,
                    steps=steps,
                    status="completed",
                    total_ms=round((time.perf_counter() - started) * 1000, 2),
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in response.tool_calls
                    ],
                }
            )

            for tc in response.tool_calls:
                tool_obj = self.tools.get(tc.name)
                if tool_obj is None:
                    output = json.dumps({"error": f"Unknown tool: {tc.name}"})
                else:
                    output = tool_obj.execute(tc.arguments)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": output,
                    }
                )
                step = Step(
                    index=idx,
                    thought=response.content,
                    tool_name=tc.name,
                    tool_args=tc.arguments,
                    tool_output=output,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                )
                self._record_step(step, steps)

        return RunResult(
            output=steps[-1].thought if steps else "",
            steps=steps,
            status="max_steps",
            total_ms=round((time.perf_counter() - started) * 1000, 2),
        )
