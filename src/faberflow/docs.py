"""Terminal rendering of architecture docs and Mermaid diagrams."""

from __future__ import annotations

import re
import shutil
import subprocess

from rich.console import Console, Group, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

_MERMAID_BLOCK = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)


def extract_mermaid(markdown: str) -> list[str]:
    return [block.strip() for block in _MERMAID_BLOCK.findall(markdown)]


def _ascii(diagram: str) -> str | None:
    binary = shutil.which("mermaid-ascii")
    if binary is None:
        return None
    proc = subprocess.run(
        [binary],
        input=diagram,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return proc.stdout if proc.returncode == 0 and proc.stdout.strip() else None


def render_diagram(diagram: str, title: str) -> RenderableType:
    art = _ascii(diagram)
    body: RenderableType = (
        Text(art)
        if art
        else Syntax(diagram, "text", theme="ansi_dark", word_wrap=True)
    )
    return Panel(body, title=title, border_style="cyan")


def render_document(
    console: Console, markdown: str, *, diagrams_only: bool = False
) -> int:
    diagrams = extract_mermaid(markdown)
    if diagrams_only:
        console.print(
            Group(
                *(
                    render_diagram(d, f"Diagram {i + 1}")
                    for i, d in enumerate(diagrams)
                )
            )
        )
        return len(diagrams)
    cursor = 0
    for index, match in enumerate(_MERMAID_BLOCK.finditer(markdown), start=1):
        prose = markdown[cursor : match.start()].strip()
        if prose:
            console.print(Markdown(prose))
        console.print(
            render_diagram(match.group(1).strip(), f"Diagram {index}")
        )
        cursor = match.end()
    tail = markdown[cursor:].strip()
    if tail:
        console.print(Markdown(tail))
    return len(diagrams)
