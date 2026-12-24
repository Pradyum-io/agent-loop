# agent-loop

[![ci](https://github.com/Pradyum-io/agent-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/Pradyum-io/agent-loop/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-09090b?style=flat&labelColor=18181b&color=22c55e)
![deps](https://img.shields.io/badge/dependencies-0-09090b?style=flat&labelColor=18181b&color=22c55e)
![license](https://img.shields.io/badge/license-MIT-09090b?style=flat&labelColor=18181b&color=27272a)

> lightweight, zero-dependency python runtime for autonomous ai agents & tool-calling loops.

---

### `// why`

Most agent frameworks bury a 50-line loop under 10,000 lines of abstractions. `agent-loop` strips it back to pure Python stdlib:

- **zero runtime dependencies** — stdlib `urllib` + `dataclasses` + `inspect`
- **model-agnostic** — built-in adapters for **OpenAI**, **Anthropic**, **Gemini**, and an offline **MockProvider** for deterministic tests
- **typed `@tool` decorator** — auto-generates JSON Schemas straight from Python type hints
- **bounded & observable** — `max_steps` guardrails, automatic retries, error-safe tool execution, and structured JSONL traces

---

### `// quickstart`

```bash
git clone https://github.com/Pradyum-io/agent-loop.git
cd agent-loop
pip install -e .

# run offline deterministic demo (no api key needed)
agent-loop demo
```

---

### `// usage`

```python
from agent_loop import Agent, OpenAIProvider, tool

@tool
def fetch_metric(service: str) -> dict:
    """Return latest latency metrics for a service."""
    return {"service": service, "p95_ms": 42, "status": "healthy"}

agent = Agent(
    provider=OpenAIProvider(model="gpt-4o-mini"),  # or AnthropicProvider / GeminiProvider
    tools=[fetch_metric],
    max_steps=6,
    trace_path="traces/run.jsonl",
)

result = agent.run("check api latency and summarize if it's healthy")
print(result.output)
```

---

### `// cli`

```bash
# offline demo
agent-loop demo --trace run.jsonl

# live run (set OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY)
agent-loop run "calculate 365 * 24 and return current utc time" --provider gemini
```

---

### `// architecture`

```text
agent_loop/
├── tools.py       # @tool decorator & automatic JSON Schema inference
├── providers.py   # OpenAI, Anthropic, Gemini & MockProvider adapters (stdlib only)
├── runner.py      # bounded Agent loop, retries, JSONL trace logger
└── cli.py         # zero-friction terminal runner & offline demo
```

---

### `// tests`

```bash
python -m unittest discover -s tests -v
```

---

<sub>built by [@Pradyum-io](https://github.com/Pradyum-io) · `automate > repeat`</sub>
