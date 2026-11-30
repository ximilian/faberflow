"""Prompt templates with global project style injection."""

from __future__ import annotations

from importlib import resources

from faberflow.paths import ProjectPaths

PROMPT_NAMES = (
    "business_analyst",
    "software_architect",
    "test_planner",
    "builder",
    "reconciliation",
    "technical_writer",
    "task_review",
)


# Prompts of agents that no longer exist (the red/green pipeline, and the
# failure reviewer and test repairer before it). Faberflow rewrites its own
# prompt files on install, so leftovers are removed rather than left to look
# live.
RETIRED_PROMPTS = (
    "phase_red",
    "phase_green",
    "syntax_recovery",
    "phase_refactor",
    "amendment_review",
    "failure_review",
    "test_repair",
)


def packaged_template(relative: str) -> str:
    return (resources.files("faberflow") / "templates" / relative).read_text(
        encoding="utf-8"
    )


def contract_rules(language: str) -> str:
    """What contract fields mean for `language`'s driver."""
    return packaged_template(f"contracts/{language}.md").strip()


class PromptLibrary:
    def __init__(self, paths: ProjectPaths) -> None:
        self.paths = paths

    def template(self, name: str) -> str:
        if name not in PROMPT_NAMES:
            raise KeyError(f"unknown prompt {name!r}")
        override = self.paths.prompts_dir / f"{name}.md"
        if override.is_file():
            return override.read_text(encoding="utf-8")
        return packaged_template(f"prompts/{name}.md")

    def style_guide(self) -> str:
        if self.paths.style_file.is_file():
            return self.paths.style_file.read_text(encoding="utf-8").strip()
        return ""

    def system_prompt(self, name: str) -> str:
        prompt = self.template(name).strip()
        style = self.style_guide()
        if style:
            prompt += "\n\n## Project Style Guidelines (mandatory)\n\n" + style
        return prompt
