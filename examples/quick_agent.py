"""Minimal offline runnable example showing custom @tool + JSONL tracing."""

from agent_loop import Agent, MockProvider, ProviderResponse, ToolCall, tool


@tool
def check_pipeline(name: str) -> dict:
    """Inspect status and latency of an automation pipeline."""
    return {"pipeline": name, "status": "healthy", "p95_ms": 38, "runs_today": 142}


def main() -> None:
    provider = MockProvider(
        script=[
            ProviderResponse(
                content="inspecting lead-sync pipeline metrics",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="check_pipeline",
                        arguments={"name": "lead-sync"},
                    )
                ],
            ),
            ProviderResponse(
                content="lead-sync is healthy (p95 38ms across 142 runs today)."
            ),
        ]
    )

    agent = Agent(
        provider=provider,
        tools=[check_pipeline],
        max_steps=4,
        on_step=lambda s: print(f"[step {s.index}] {s.tool_name or 'final'} -> {s.tool_output or s.thought}"),
    )
    res = agent.run("is the lead-sync pipeline healthy?")
    print(f"\nfinal ({res.status}, {res.total_ms}ms): {res.output}")


if __name__ == "__main__":
    main()
