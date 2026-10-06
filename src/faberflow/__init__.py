"""Faberflow: deterministic, local-first, config-driven SDLC AI pipeline."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("faberflow")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without metadata
    __version__ = "0.0.0"
