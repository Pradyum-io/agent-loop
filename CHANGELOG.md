# Changelog

All notable changes to `agent-loop` are documented here.

## [0.1.0] - 2026-12-25

### Added
- Typed `@tool` decorator with automatic JSON Schema inference (`agent_loop/tools.py`)
- Zero-dependency stdlib adapters for OpenAI, Anthropic, Gemini, and offline `MockProvider` (`agent_loop/providers.py`)
- Bounded `Agent` loop with `max_steps`, retry backoff, error-safe tool execution, and JSONL step tracing (`agent_loop/runner.py`)
- Terminal CLI (`agent-loop demo`, `agent-loop run`) (`agent_loop/cli.py`)
- Unit test suite and GitHub Actions CI matrix across Python 3.10–3.12
