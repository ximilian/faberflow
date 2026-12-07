"""Client for the bundled Kotlin parser helper (`ktast/KtAst.java`).

The helper parses with the Kotlin compiler's own PSI parser, which only exists
as a JVM library. It is written in Java so a JDK (or just a JRE that ships
`jdk.compiler`) can build it without `kotlinc`. The compiler jars are fetched
once from Maven Central, verified against pinned digests and cached, like the
Go driver caches its helper binary. Set `FABERFLOW_KTAST_LIBS` to a directory
of the pinned jars to work offline.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

_MAVEN = "https://repo1.maven.org/maven2"
# (maven path, sha256). Bumping Kotlin means updating every digest.
_LIBS: tuple[tuple[str, str], ...] = (
    (
        "org/jetbrains/kotlin/kotlin-compiler-embeddable/2.2.21/"
        "kotlin-compiler-embeddable-2.2.21.jar",
        "9588fa696ac5507af764fd5660df6894185e12704ec1bc3f5cb772af4987f295",
    ),
    (
        "org/jetbrains/kotlin/kotlin-stdlib/2.2.21/kotlin-stdlib-2.2.21.jar",
        "6558a3d233da56a20934b32159f9db5f86ed5816ef098f78a2c223dc6abb79dd",
    ),
    (
        "org/jetbrains/kotlin/kotlin-script-runtime/2.2.21/"
        "kotlin-script-runtime-2.2.21.jar",
        "2b1519b427b514d1536c1b425674b03fe914af637924028e9959c6625442df51",
    ),
    (
        "org/jetbrains/kotlin/kotlin-reflect/1.6.10/kotlin-reflect-1.6.10.jar",
        "3277ac102ae17aad10a55abec75ff5696c8d109790396434b496e75087854203",
    ),
    (
        "org/jetbrains/kotlin/kotlin-daemon-embeddable/2.2.21/"
        "kotlin-daemon-embeddable-2.2.21.jar",
        "91c0673c22e44b054ae0314d323860ebe1f3aff3f0ebc74fff82c4733dde09be",
    ),
    (
        "org/jetbrains/kotlinx/kotlinx-coroutines-core-jvm/1.8.0/"
        "kotlinx-coroutines-core-jvm-1.8.0.jar",
        "9860906a1937490bf5f3b06d2f0e10ef451e65b95b269f22daf68a3d1f5065c5",
    ),
    (
        "org/jetbrains/intellij/deps/trove4j/1.0.20200330/"
        "trove4j-1.0.20200330.jar",
        "c5fd725bffab51846bf3c77db1383c60aaaebfe1b7fe2f00d23fe1b7df0a439d",
    ),
    (
        "org/jetbrains/annotations/13.0/annotations-13.0.jar",
        "ace2a10dc8e2d5fd34925ecac03e4988b2c0f851650c94b8cef49ba1bd111478",
    ),
)
_REQUEST_TIMEOUT_SECONDS = 60
_BUILD_LOCK = threading.Lock()


class KotlinToolchainError(RuntimeError):
    pass


@dataclass
class KtDecl:
    kind: str
    name: str
    parent: str
    start: int
    end: int
    node_start: int
    header_end: int
    public: bool
    private: bool
    abstract: bool
    body: str
    body_start: int = -1
    body_end: int = -1
    body_text: str = ""
    class_open: int = -1
    class_close: int = -1
    annotations: list[dict[str, Any]] = field(default_factory=list)
    expected: str | None = None

    @property
    def qualified(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


@dataclass
class KtFile:
    data: bytes
    package: dict[str, Any] | None
    imports: list[dict[str, Any]]
    decls: list[KtDecl]
    errors: list[dict[str, Any]]

    def text(self, start: int, end: int) -> str:
        return self.data[start:end].decode("utf-8")

    @property
    def package_end(self) -> int:
        return self.package["end"] if self.package else 0


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "faberflow"


def _java() -> str:
    java = shutil.which("java")
    if java is None:
        raise KotlinToolchainError(
            "a JDK (`java`) is required for the Kotlin language driver"
        )
    return java


def _fetch_lib(maven_path: str, digest: str, target: Path) -> None:
    override = os.environ.get("FABERFLOW_KTAST_LIBS")
    name = maven_path.rsplit("/", 1)[1]
    if override:
        data = (Path(override) / name).read_bytes()
    else:
        try:
            with urllib.request.urlopen(  # nosec B310
                f"{_MAVEN}/{maven_path}", timeout=120
            ) as response:
                data = response.read()
        except OSError as exc:
            raise KotlinToolchainError(
                f"cannot download {name} from Maven Central ({exc}); set "
                "FABERFLOW_KTAST_LIBS to a directory holding the jars"
            ) from exc
    if hashlib.sha256(data).hexdigest() != digest:
        raise KotlinToolchainError(f"{name} does not match its pinned digest")
    target.write_bytes(data)


def _compile(source: Path, classpath: str, out: Path) -> None:
    javac = shutil.which("javac")
    argv = (
        [javac]
        if javac
        else [_java(), "-m", "jdk.compiler/com.sun.tools.javac.Main"]
    )
    proc = subprocess.run(
        [*argv, "-nowarn", "-cp", classpath, "-d", str(out), str(source)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise KotlinToolchainError(
            f"failed to build the Kotlin parser helper: {proc.stderr.strip()}"
        )


def helper_classpath() -> str:
    """Build (once per helper revision) and return the helper's classpath."""
    source = resources.files("faberflow.drivers") / "ktast" / "KtAst.java"
    code = source.read_bytes()
    digest = hashlib.sha256(
        code + "".join(d for _, d in _LIBS).encode()
    ).hexdigest()[:16]
    root = _cache_dir() / f"ktast-{digest}"
    ready = root / "ready"
    libs = root / "lib"
    classes = root / "classes"
    classpath = ":".join(
        [str(classes), *(str(libs / p.rsplit("/", 1)[1]) for p, _ in _LIBS)]
    )
    if ready.is_file():
        return classpath
    with _BUILD_LOCK:
        if ready.is_file():
            return classpath
        _java()
        root.mkdir(parents=True, exist_ok=True)
        libs.mkdir(exist_ok=True)
        for maven_path, digest_ in _LIBS:
            target = libs / maven_path.rsplit("/", 1)[1]
            if target.is_file():
                continue
            tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
            _fetch_lib(maven_path, digest_, tmp)
            os.replace(tmp, target)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp, "KtAst.java")
            file.write_bytes(code)
            shutil.rmtree(classes, ignore_errors=True)
            classes.mkdir()
            _compile(file, classpath, classes)
        ready.write_text("ok")
    return classpath


class _Server:
    """One long-lived JVM answering parse requests, one line at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _start(self) -> subprocess.Popen[str]:
        proc = subprocess.Popen(
            [
                _java(),
                "-Xss16m",
                "-XX:+UseSerialGC",
                "-XX:TieredStopAtLevel=1",
                "-cp",
                helper_classpath(),
                "KtAst",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        return proc

    def request(self, filepath: str, source: str) -> dict[str, Any]:
        line = (
            base64.b64encode(filepath.encode()).decode()
            + "\t"
            + base64.b64encode(source.encode()).decode()
            + "\n"
        )
        with self._lock:
            for attempt in (1, 2):
                if self._proc is None or self._proc.poll() is not None:
                    self._proc = self._start()
                proc = self._proc
                assert proc.stdin is not None and proc.stdout is not None
                # A wedged parser must not hang the pipeline.
                timer = threading.Timer(_REQUEST_TIMEOUT_SECONDS, proc.kill)
                timer.start()
                try:
                    proc.stdin.write(line)
                    proc.stdin.flush()
                    reply = proc.stdout.readline()
                except BrokenPipeError, OSError:
                    reply = ""
                finally:
                    timer.cancel()
                if reply:
                    return json.loads(reply)
                proc.kill()
                self._proc = None
                if attempt == 2:
                    break
        raise KotlinToolchainError(
            "the Kotlin parser helper stopped responding"
        )

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.kill()
            self._proc = None


_SERVER = _Server()
atexit.register(_SERVER.close)


def parse_kotlin(source: str, filepath: str = "input.kt") -> KtFile:
    raw = _SERVER.request(filepath, source)
    if not raw.get("ok"):
        raise KotlinToolchainError(
            f"Kotlin parser helper failed: {raw.get('error')}"
        )
    return KtFile(
        data=source.encode("utf-8"),
        package=raw["package"],
        imports=raw["imports"],
        decls=[KtDecl(**d) for d in raw["decls"]],
        errors=raw["errors"],
    )
