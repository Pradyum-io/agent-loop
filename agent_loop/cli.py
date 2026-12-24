from __future__ import annotations

import argparse
import datetime as dt
import math
import sys

from .providers import (
    AnthropicProvider,
    GeminiProvider,
    MockProvider,
    OpenAIProvider,
    Provider,
    ProviderResponse,
    ToolCall,
)
from .runner import Agent, Step
from .tools import tool


@tool
def utc_now() -> str:
    """Return the current UTC ISO-8601 timestamp."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


@tool
def calculate(expression: str) -> str:
    """Evaluate a basic math expression safely (digits and +-*/(). only)."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression).issubset(allowed):
        return "error: unsupported characters in expression"
    return str(eval(expression, {"__builtins__": {}}, {"pi": math.pi}))  # noqa: S307


def _print_step(step: Step) -> None:
    if step.tool_name:
        print(
            f"  [{step.index}] tool:{step.tool_name}({step.tool_args}) -> {step.tool_output} ({step.elapsed_ms}ms)"
        )
    else:
        print(f"  [{step.index}] done ({step.elapsed_ms}ms)")


def _build_provider(name: str, model: str | None) -> Provider:
    if name == "openai":
        return OpenAIProvider(model=model or "gpt-4o-mini")
    if name == "anthropic":
        return AnthropicProvider(model=model or "claude-3-5-sonnet-latest")
    if name == "gemini":
        return GeminiProvider(model=model or "gemini-2.5-flash")
    if name == "mock":
        return MockProvider(
            script=[
                ProviderResponse(
                    content="checking timestamp and computing estimate",
                    tool_calls=[
                        ToolCall(id="c1", name="utc_now", arguments={}),
                        ToolCall(id="c2", name="calculate", arguments={"expression": "24 * 60"}),
                    ],
                ),
                ProviderResponse(
                    content="demo complete — 2 tools executed cleanly in one bounded loop (1440 mins/day)."
                ),
            ]
        )
    raise ValueError(f"Unknown provider: {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-loop",
        description="minimalist zero-dependency python autonomous agent & tool-calling runtime",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="run an offline deterministic tool-calling demo")
    demo_p.add_argument("--trace", help="optional JSONL file to save step traces")

    run_p = sub.add_parser("run", help="run an agent task against a model provider")
    run_p.add_argument("task", help="prompt or goal for the agent")
    run_p.add_argument(
        "--provider",
        choices=["mock", "openai", "anthropic", "gemini"],
        default="mock",
    )
    run_p.add_argument("--model", help="override default provider model")
    run_p.add_argument("--max-steps", type=int, default=8)
    run_p.add_argument("--trace", help="optional JSONL file to save step traces")

    args = parser.parse_args(argv)

    if args.command == "demo":
        provider = _build_provider("mock", None)
        agent = Agent(
            provider=provider,
            tools=[utc_now, calculate],
            trace_path=args.trace,
            on_step=_print_step,
        )
        print(">_ agent-loop demo")
        result = agent.run("check utc time and calculate minutes per day")
        print(f"\noutput: {result.output}")
        print(f"status: {result.status} · steps: {len(result.steps)} · {result.total_ms}ms")
        return 0

    provider = _build_provider(args.provider, args.model)
    agent = Agent(
        provider=provider,
        tools=[utc_now, calculate],
        max_steps=args.max_steps,
        trace_path=args.trace,
        on_step=_print_step,
    )
    print(f">_ agent-loop [{args.provider}]")
    result = agent.run(args.task)
    print(f"\noutput: {result.output}")
    print(f"status: {result.status} · steps: {len(result.steps)} · {result.total_ms}ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
