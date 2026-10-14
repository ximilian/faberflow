"""Host-side Canonical Workshop bootstrap."""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from faberflow.config import FaberflowConfig
from faberflow.paths import ProjectPaths

Reporter = Callable[[str], None]
SANDBOX_STATE_ROOT = ".local/state/faberflow"
SANDBOX_PROJECT_DIR = "/project"


class WorkshopError(RuntimeError):
    pass


@dataclass
class WorkshopClient:
    project: Path
    binary: str = "workshop"

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def run(
        self, *args: str, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            [self.binary, "--project", str(self.project), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if check and proc.returncode != 0:
            output = (proc.stderr or proc.stdout).strip()
            raise WorkshopError(f"workshop {' '.join(args)} failed: {output}")
        return proc

    def status(self, name: str) -> str | None:
        proc = self.run("info", name, check=False)
        if proc.returncode != 0:
            return None
        try:
            info = yaml.safe_load(proc.stdout) or {}
        except yaml.YAMLError:
            return "unknown"
        if isinstance(info, dict):
            for key, value in info.items():
                if str(key).lower() == "status":
                    return str(value)
        return "unknown"

    def exec(self, name: str, command: str, *, root: bool = False) -> str:
        args = ["exec", "-I"]
        if root:
            args += ["--uid", "0", "--gid", "0"]
        return self.run(*args, name, "--", "sh", "-c", command).stdout


@dataclass
class OrphanReport:
    stray_directories: list[Path] = field(default_factory=list)
    dangling_metadata: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.stray_directories and not self.dangling_metadata


def preflight_orphan_check(paths: ProjectPaths) -> OrphanReport:
    """Read-only host check; never prune from the host (sandbox paths)."""
    report = OrphanReport()
    if paths.worktrees_dir.is_dir():
        for session_dir in paths.worktrees_dir.iterdir():
            if not session_dir.is_dir():
                continue
            for wt in session_dir.iterdir():
                link = wt / ".git"
                if not link.is_file():
                    report.stray_directories.append(wt)
                    continue
                gitdir = (
                    link.read_text(encoding="utf-8")
                    .removeprefix("gitdir:")
                    .strip()
                )
                if not (
                    paths.root / ".git" / "worktrees" / Path(gitdir).name
                ).is_dir():
                    report.stray_directories.append(wt)
    meta_root = paths.root / ".git" / "worktrees"
    marker = "/.faberflow/worktrees/"
    if meta_root.is_dir():
        for meta in meta_root.iterdir():
            gitdir_file = meta / "gitdir"
            if not gitdir_file.is_file():
                continue
            target = gitdir_file.read_text(encoding="utf-8").strip()
            if marker not in target:
                continue
            host_path = (
                paths.root
                / ".faberflow"
                / "worktrees"
                / target.split(marker, 1)[1]
            )
            if not host_path.exists():
                report.dangling_metadata.append(meta.name)
    return report


def _definition_path(paths: ProjectPaths, name: str) -> Path:
    return paths.root / ".workshop" / f"{name}.yaml"


def project_state_slug(paths: ProjectPaths) -> str:
    """Per-project state dir name; same-named projects must not collide."""
    digest = hashlib.sha256(str(paths.root.resolve()).encode()).hexdigest()
    return f"{paths.root.name or 'project'}-{digest[:12]}"


def link_sandbox_state(
    paths: ProjectPaths, client: WorkshopClient, name: str, report: Reporter
) -> Path:
    """Point `.faberflow/state.db` at sandbox-local storage.

    Keeps the DB from ever crossing the host mount. Returns the sandbox
    directory that holds it.
    """
    slug = project_state_slug(paths)
    sandbox_dir = client.exec(
        name,
        f'dir="$HOME/{SANDBOX_STATE_ROOT}/"{shlex.quote(slug)}; '
        'mkdir -p "$dir" && chmod 700 "$dir" && printf %s "$dir"',
    ).strip()
    if not sandbox_dir.startswith("/"):
        raise WorkshopError(
            f"unexpected sandbox state directory: {sandbox_dir!r}"
        )
    target = Path(sandbox_dir) / "state.db"
    link = paths.state_db
    paths.dir.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if Path(link.readlink()) == target:
            report(f"state.db already linked to sandbox storage {target}")
            return Path(sandbox_dir)
        link.unlink()
    elif link.exists():
        report(
            f"[yellow]warning[/]: {link} is a regular file on the host; "
            "leaving it untouched"
        )
        return Path(sandbox_dir)
    link.symlink_to(target)
    report(f"linked {link} -> {target} (sandbox-local)")
    return Path(sandbox_dir)


def sync_sandbox_env(
    client: WorkshopClient, name: str, state_dir: Path, report: Reporter
) -> None:
    """Install the project's `dev` group into a sandbox-local virtualenv."""
    venv = state_dir / "venv"
    client.exec(
        name,
        f"cd {SANDBOX_PROJECT_DIR} && "
        f"UV_PROJECT_ENVIRONMENT={shlex.quote(str(venv))} "
        "uv sync --no-install-project --group dev",
    )
    report(f"synced project environment at {venv} (sandbox-local)")


def activate_sandbox_venv(paths: ProjectPaths) -> Path | None:
    """Put the sandbox venv first on PATH so tests and formatters use it."""
    link = paths.state_db
    if not link.is_symlink():
        return None
    venv = Path(os.readlink(link)).parent / "venv"
    if not (venv / "bin" / "python").exists():
        return None
    bin_dir = str(venv / "bin")
    entries = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    os.environ["VIRTUAL_ENV"] = str(venv)
    os.environ["PATH"] = os.pathsep.join(
        [bin_dir, *(p for p in entries if p != bin_dir)]
    )
    return venv


def bootstrap(
    paths: ProjectPaths,
    config: FaberflowConfig,
    report: Reporter,
    client: WorkshopClient | None = None,
) -> None:
    client = client or WorkshopClient(paths.root)
    sandbox = config.sandbox
    if not client.available():
        raise WorkshopError(
            "the `workshop` CLI is not installed (snap install workshop)"
        )
    if not (paths.root / ".git").exists():
        raise WorkshopError(f"{paths.root} is not a git repository")

    if _definition_path(paths, sandbox.name).is_file():
        report(f"workshop definition .workshop/{sandbox.name}.yaml exists")
    else:
        args = ["init", sandbox.name, "--base", sandbox.base]
        if sandbox.sdks:
            args += ["--sdks", ",".join(sandbox.sdks)]
        client.run(*args)
        report(f"created workshop definition .workshop/{sandbox.name}.yaml")

    status = client.status(sandbox.name)
    if status is None:
        report(
            f"launching workshop {sandbox.name!r} (this may take a while)..."
        )
        client.run("launch", sandbox.name)
    elif status.lower() not in ("ready", "waiting"):
        report(f"starting workshop {sandbox.name!r} (status: {status})")
        client.run("start", sandbox.name)
    else:
        report(f"workshop {sandbox.name!r} is {status}")

    for mount in sandbox.mounts:
        client.run(
            "remount",
            f"{sandbox.name}/{mount.plug}",
            str(Path(mount.source).expanduser().resolve()),
        )
        report(f"mounted {mount.source} -> {mount.plug}")

    if sandbox.apt_packages:
        packages = " ".join(shlex.quote(p) for p in sandbox.apt_packages)
        client.exec(
            sandbox.name,
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive "
            f"apt-get install -y -qq {packages}",
            root=True,
        )
        report(f"installed sandbox packages: {', '.join(sandbox.apt_packages)}")

    state_dir = link_sandbox_state(paths, client, sandbox.name, report)
    if (
        config.language.name == "python"
        and (paths.root / "pyproject.toml").is_file()
    ):
        sync_sandbox_env(client, sandbox.name, state_dir, report)

    orphans = preflight_orphan_check(paths)
    if orphans.clean:
        report("pre-flight: no orphaned worktrees")
    else:
        for path in orphans.stray_directories:
            report(f"[yellow]pre-flight[/]: stray worktree directory {path}")
        for meta in orphans.dangling_metadata:
            report(
                f"[yellow]pre-flight[/]: dangling worktree metadata "
                f".git/worktrees/{meta}"
            )
        report("run `faberflow gc` inside the sandbox to clean up")
