"""Faberflow: deterministic, config-driven SDLC AI pipeline."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

from faberflow.git import describe_revision

try:
    _base_version = version("faberflow")
except (
    PackageNotFoundError
):  # pragma: no cover - running from a source tree without metadata
    _base_version = "0.0.0"

COMMIT_METADATA_FILE = "GIT_COMMIT"


def _installed_commit() -> str:
    try:
        stamped = distribution("faberflow").read_text(COMMIT_METADATA_FILE)
    except PackageNotFoundError:
        stamped = None
    if stamped and stamped.strip():
        return stamped.strip()
    return describe_revision(Path(__file__).resolve().parents[2])


def _resolve_version() -> str:
    commit = _installed_commit()
    return f"{_base_version}.{commit}" if commit else _base_version


__version__ = _resolve_version()


def format_version(value: str = __version__) -> str:
    """Rich-formatted version string."""
    return f"[bold green]{value}[/]"
