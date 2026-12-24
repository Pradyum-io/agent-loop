import json
import tempfile
import unittest
from pathlib import Path

from agent_loop import Agent, MockProvider, ProviderResponse, ToolCall, tool
from agent_loop.cli import main as cli_main


@tool
def add(a: int, b: int) -> int:
    """Add two integers together."""
    return a + b


@tool
def explode(reason: str) -> str:
    """Always raise an error to test graceful capture."""
    raise RuntimeError(reason)


class TestAgentLoop(unittest.TestCase):
    def test_tool_schema_inference(self) -> None:
        self.assertEqual(add.name, "add")
        self.assertEqual(add.description, "Add two integers together.")
        self.assertEqual(
            add.parameters,
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        )
        self.assertEqual(add.to_openai_schema()["function"]["name"], "add")
        self.assertEqual(add.to_anthropic_schema()["name"], "add")
        self.assertEqual(add.to_gemini_schema()["name"], "add")

    def test_multi_step_tool_loop_and_jsonl_trace(self) -> None:
        provider = MockProvider(
            script=[
                ProviderResponse(
                    content="need to add numbers",
                    tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 19, "b": 23})],
                ),
                ProviderResponse(content="the answer is 42"),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "run.jsonl"
            agent = Agent(provider=provider, tools=[add], trace_path=trace)
            res = agent.run("what is 19 + 23?")

            self.assertEqual(res.status, "completed")
            self.assertEqual(res.output, "the answer is 42")
            self.assertEqual(len(res.steps), 2)
            self.assertEqual(res.steps[0].tool_name, "add")
            self.assertEqual(res.steps[0].tool_output, "42")

            lines = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["tool_name"], "add")

    def test_tool_error_is_captured_not_crashed(self) -> None:
        provider = MockProvider(
            script=[
                ProviderResponse(
                    content="calling risky tool",
                    tool_calls=[ToolCall(id="c1", name="explode", arguments={"reason": "boom"})],
                ),
                ProviderResponse(content="recovered cleanly"),
            ]
        )
        agent = Agent(provider=provider, tools=[explode])
        res = agent.run("test recovery")
        self.assertEqual(res.status, "completed")
        self.assertIn("RuntimeError: boom", res.steps[0].tool_output or "")
        self.assertEqual(res.output, "recovered cleanly")

    def test_max_steps_guard(self) -> None:
        loop_resp = ProviderResponse(
            content="looping",
            tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 1, "b": 1})],
        )
        provider = MockProvider(script=[loop_resp, loop_resp, loop_resp])
        agent = Agent(provider=provider, tools=[add], max_steps=2)
        res = agent.run("infinite loop")
        self.assertEqual(res.status, "max_steps")
        self.assertEqual(len(res.steps), 2)

    def test_cli_demo(self) -> None:
        self.assertEqual(cli_main(["demo"]), 0)


if __name__ == "__main__":
    unittest.main()
