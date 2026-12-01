# LLM providers

Every agent runs on a provider and model chosen in `llm`. `llm.default` applies to all agents;
`llm.agents` overrides it per agent, and may even switch provider:

```yaml
llm:
  default: {provider: openrouter, model: anthropic/claude-sonnet-4.5, temperature: 0.0}
  agents:
    software_architect: {provider: copilot, model: claude-opus-4.5}
    builder: {model: openai/gpt-5}                   # same provider: inherits temperature
    technical_writer: {model: google/gemini-3-flash-preview}
  options:
    openrouter: {data_collection: deny}
```

Agent names: `business_analyst`, `software_architect`, `test_planner`, `builder`, `reconciliation`,
`technical_writer`, `task_review`. The `builder` writes a task's tests and code in one run and does
the cleanup itself, so give it your strongest coding model; `task_review` only reads, and a
different model than the builder's makes a more independent review. Model names are passed to
the provider exactly as written (there are no aliases).

| Provider | Credential (environment, first one set wins) | `temperature` / `seed` / `max_tokens` | `llm.options.<provider>` |
| --- | --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | yes | `base_url` (any OpenAI-compatible endpoint) |
| `openrouter` | `OPENROUTER_API_KEY` | yes | `require_parameters`, `data_collection` (`allow`/`deny`), `zdr`, `structured_method`, `prompt_cache`, `prompt_cache_ttl`; per-agent `reasoning_effort` |
| `copilot` | `COPILOT_GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_TOKEN` | no | none |

## Rules

- **Overrides.** An override that keeps the default provider inherits the unset fields of
  `llm.default`. An override that switches provider must set `model` and inherits nothing.
  Parameters a provider does not support are rejected when the config loads.
- **Credentials never live in the config.** Faberflow checks the variables of every provider in use
  before the first agent runs, and `language.pass_env` may not contain any of them.

## OpenRouter

Uses the OpenAI-compatible gateway; models are `vendor/model` slugs. Structured output defaults to
tool calling (`structured_method: function_calling`) because it is routable on most endpoints.
`require_parameters: true` restricts routing to endpoints supporting every request parameter, so
combine it with `seed` only for models that accept it. OpenRouter requests include usage accounting
(`usage: {include: true}`), reporting exact per-call USD cost and token counts when `llm.show_usage`
is enabled.

`reasoning_effort` (`minimal`, `low`, `medium`, `high`) is set per agent, for example
`agents: {builder: {reasoning_effort: low}}`. It is sent as `reasoning: {effort: ...}`; other
providers reject it when the config loads. Reasoning tokens count against `max_tokens`, so a low
effort setting helps when the output is truncated.

`prompt_cache` (default `true`) enables prompt caching. Anthropic models only cache when asked, so
Faberflow sends a top-level `cache_control` (the breakpoint follows the growing history) and marks
the system prompt and task as explicit breakpoints, which still hit when later context changes.
Cache reads cost about 0.1x the input price and writes 1.25x; `prompt_cache_ttl: 1h` keeps the
cache for an hour at 2x per write (default `5m`). Hits appear as cached tokens in `faberflow cost`.
Set `prompt_cache: false` to turn it off.

## Copilot

Needs the optional dependency (`uv sync --extra copilot`, or `pip install "faberflow[copilot]"`) and
a Copilot subscription. The SDK downloads its runtime on first use, so the sandbox needs network
access, or run `python -m copilot download-runtime` beforehand.

A Copilot session runs the whole tool loop itself: Faberflow registers only its own worktree tools
(every Copilot built-in tool is disabled, every other permission request is rejected) and its
`AccessPolicy` still decides every write. Planning answers (requirements, plan) use the SDK's strict
structured output; the full model validation still runs locally with one corrective retry. Coding
agents return no structured answer on any provider: their edits are judged by the tests. Context
management is the SDK's, so Faberflow's working set, tool-output receipts and `limits.history_tokens`
/ `limits.working_set_tokens` apply to other providers only (edit tools still return the updated
file). One agent
run costs one Copilot prompt, and `max_tool_iterations` caps its tool calls. Per-call token counts
and native premium-request multipliers from `assistant.usage` events are recorded in the audit trail
and shown when `llm.show_usage` is enabled. Billed cost is recorded per call in the cost ledger
(`faberflow help logs`); the provider's upstream breakdown is kept beside it as reported.
