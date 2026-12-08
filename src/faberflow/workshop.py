"""Host-side Canonical Workshop bootstrap."""

from __future__ import annotations

import base64
import hashlib
import shlex
import shutil
import subprocess
import tomllib
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from faberflow import COMMIT_METADATA_FILE, __version__, format_version
from faberflow.config import FaberflowConfig
from faberflow.git import describe_revision
from faberflow.paths import ProjectPaths
from faberflow.scaffold import refresh_prompts

Reporter = Callable[[str], None]
WheelBuilder = Callable[[Path, Path], Path]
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

    def shell(self, name: str) -> int:
        """Interactive shell: stdio must stay attached, so no capture."""
        argv = [self.binary, "--project", str(self.project), "shell", name]
        return subprocess.run(argv, check=False).returncode

    def info(self, name: str) -> dict[str, str] | None:
        proc = self.run("info", name, check=False)
        if proc.returncode != 0:
            return None
        try:
            raw = yaml.safe_load(proc.stdout) or {}
        except yaml.YAMLError:
            return {"status": "unknown"}
        if not isinstance(raw, dict):
            return {"status": "unknown"}
        return {
            str(k).lower(): str(v)
            for k, v in raw.items()
            if isinstance(v, str | int | float | bool)
        }

    def status(self, name: str) -> str | None:
        info = self.info(name)
        if info is None:
            return None
        return info.get("status", "unknown")

    def hostname(self, name: str) -> str | None:
        info = self.info(name)
        if info is None:
            return None
        host = info.get("hostname", "").strip()
        return host or None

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
) -> None:
    """Point `.faberflow/state.db` at sandbox-local storage.

    Keeps the DB from ever crossing the host mount.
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
            return
        link.unlink()
    elif link.exists():
        report(
            f"[yellow]warning[/]: {link} is a regular file on the host; "
            "leaving it untouched"
        )
        return
    link.symlink_to(target)
    report(f"linked {link} -> {target} (sandbox-local)")


def find_source_checkout() -> Path | None:
    """The Faberflow source tree this process runs from, if it is one."""
    root = Path(__file__).resolve().parents[2]
    try:
        data = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
    except OSError, tomllib.TOMLDecodeError:
        return None
    return root if data.get("project", {}).get("name") == "faberflow" else None


def _stamp_wheel_commit(wheel: Path, commit: str) -> None:
    """Record `commit` in the wheel's `.dist-info/` for the sandbox."""
    data = f"{commit}\n".encode()
    digest = (
        base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    tmp = wheel.with_suffix(".whl.tmp")
    with (
        zipfile.ZipFile(wheel, "r") as zin,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout,
    ):
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename.endswith(".dist-info/RECORD"):
                dist_info = item.filename.split("/", 1)[0]
                entry = f"{dist_info}/{COMMIT_METADATA_FILE}"
                zout.writestr(entry, data)
                raw += f"{entry},sha256={digest},{len(data)}\n".encode()
            zout.writestr(item, raw)
    tmp.replace(wheel)


def build_wheel(source: Path, out_dir: Path) -> Path:
    """Build the single Faberflow wheel of `source` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("faberflow-*.whl"):
        stale.unlink()
    try:
        proc = subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(out_dir), str(source)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise WorkshopError(f"cannot run `uv build`: {exc}") from exc
    wheels = list(out_dir.glob("faberflow-*.whl"))
    if proc.returncode != 0 or len(wheels) != 1:
        output = (proc.stderr or proc.stdout).strip()
        raise WorkshopError(f"uv build failed: {output}")
    if commit := describe_revision(source):
        _stamp_wheel_commit(wheels[0], commit)
    return wheels[0]


def install_faberflow(
    paths: ProjectPaths,
    config: FaberflowConfig,
    client: WorkshopClient,
    report: Reporter,
    builder: WheelBuilder = build_wheel,
) -> None:
    """Install the host's Faberflow into the sandbox so `faberflow` runs there.

    A source checkout is built into a wheel under `.faberflow/vendor/` (the
    project mount is the only host path the sandbox sees); any other install
    pulls the same release from the package index.
    """
    extra = "[copilot]" if "copilot" in config.llm.providers_in_use() else ""
    source = find_source_checkout()
    if source is None:
        spec = f"faberflow{extra}=={__version__}"
        origin = f"release {__version__} from the package index"
    else:
        wheel = builder(source, paths.vendor_dir)
        relative = wheel.relative_to(paths.root).as_posix()
        spec = f"faberflow{extra} @ file://{SANDBOX_PROJECT_DIR}/{relative}"
        origin = f"wheel built from {source}"
    name = config.sandbox.name
    client.exec(
        name, f"uv tool install --force --reinstall {shlex.quote(spec)}"
    )
    # A login shell is what `workshop shell` opens.
    version = client.exec(name, "bash -lc 'faberflow version'").strip()
    report(
        f"faberflow {format_version(version)} is available in the sandbox "
        f"({origin})"
    )
    if refreshed := refresh_prompts(paths):
        names = ", ".join(p.name for p in refreshed)
        report(f"refreshed prompt templates: {names}")


def bootstrap(
    paths: ProjectPaths,
    config: FaberflowConfig,
    report: Reporter,
    client: WorkshopClient | None = None,
    builder: WheelBuilder = build_wheel,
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

    link_sandbox_state(paths, client, sandbox.name, report)
    install_faberflow(paths, config, client, report, builder)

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


def install_into_sandbox(
    paths: ProjectPaths,
    config: FaberflowConfig,
    report: Reporter,
    client: WorkshopClient | None = None,
    builder: WheelBuilder = build_wheel,
) -> None:
    """Install Faberflow into a running sandbox; nothing else is changed."""
    client = client or WorkshopClient(paths.root)
    name = config.sandbox.name
    if not client.available():
        raise WorkshopError(
            "the `workshop` CLI is not installed (snap install workshop)"
        )
    status = client.status(name)
    if status is None or status.lower() not in ("ready", "waiting"):
        raise WorkshopError(
            f"workshop {name!r} is not running ({status or 'missing'}); "
            "run `faberflow bootstrap` first"
        )
    install_faberflow(paths, config, client, report, builder)


def open_shell(
    paths: ProjectPaths,
    config: FaberflowConfig,
    client: WorkshopClient | None = None,
) -> int:
    """Open the sandbox shell for this project; return its exit code."""
    client = client or WorkshopClient(paths.root)
    name = config.sandbox.name
    if not client.available():
        raise WorkshopError(
            "the `workshop` CLI is not installed (snap install workshop)"
        )
    status = client.status(name)
    if status is None or status.lower() not in ("ready", "waiting"):
        raise WorkshopError(
            f"workshop {name!r} is not running ({status or 'missing'}); "
            "run `faberflow bootstrap` first"
        )
    return client.shell(name)


def sandbox_uri(
    paths: ProjectPaths,
    config: FaberflowConfig,
    *,
    ssh: bool = False,
    client: WorkshopClient | None = None,
) -> str:
    """Return the VS Code Remote-SSH URI (or SSH hostname) of the sandbox."""
    client = client or WorkshopClient(paths.root)
    name = config.sandbox.name
    if not client.available():
        raise WorkshopError(
            "the `workshop` CLI is not installed (snap install workshop)"
        )
    info = client.info(name)
    status = None if info is None else info.get("status", "unknown")
    if status is None or status.lower() not in ("ready", "waiting"):
        raise WorkshopError(
            f"workshop {name!r} is not running ({status or 'missing'}); "
            "run `faberflow bootstrap` first"
        )
    hostname = (info or {}).get("hostname", "").strip()
    if not hostname:
        raise WorkshopError(f"workshop {name!r} did not report a hostname")
    if ssh:
        return hostname
    return f"vscode-remote://ssh-remote+{hostname}{SANDBOX_PROJECT_DIR}"
