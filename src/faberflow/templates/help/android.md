# Kotlin and Android projects

`faberflow init -l kotlin` (default when `settings.gradle(.kts)` exists) drives a Gradle project through
the same TDD pipeline as Python and Go. It covers plain Kotlin and Android **local unit tests**
(JUnit, Robolectric). Java sources are not edited, and tests that need a device or emulator
(`src/androidTest`, `connectedAndroidTest`) are out of scope: that directory is read-only for agents
and is never run.

## Requirements (inside the sandbox)

`faberflow init -l kotlin` adds these apt packages to `sandbox.apt_packages` (Ubuntu 26.04):
`openjdk-17-jdk-headless`, `google-android-cmdline-tools-19.0-installer`,
`google-android-platform-36-installer`, `google-android-build-tools-36.0.0-installer`.
Adjust the platform and build-tools packages to the project's `compileSdk`/`buildToolsVersion`.
The installers download the SDK from Google and need network access once.

- The SDK lives in `/usr/lib/android-sdk`. Export `ANDROID_HOME=/usr/lib/android-sdk` and
  `JAVA_HOME` in the sandbox login shell (both are forwarded to tests), or commit a git-ignored
  `local.properties` with `sdk.dir`.
- The project needs an executable `./gradlew` and a JDK matching its Android Gradle Plugin.
- The Kotlin parser helper (`src/faberflow/drivers/ktast/KtAst.java`) is built on first use with the
  JDK from the Kotlin compiler jars, which are downloaded from Maven Central into
  `$XDG_CACHE_HOME/faberflow/` and verified by SHA-256. Offline: put the pinned jars in a directory
  and set `FABERFLOW_KTAST_LIBS` to it.
- Optional: `ktfmt` on `PATH` formats written files (`language.formatter` overrides the command).
  Without it files are written unformatted.

## How a run maps to Gradle

| Faberflow | Gradle |
| --- | --- |
| Test command | `./gradlew --console=plain --no-daemon {targets}` (`test_timeout_seconds: 1800`) |
| `{targets}` for a task | `:module:test`, or `:module:testDebugUnitTest` when the module's build file applies an Android plugin |
| Whole-suite runs | `test` |
| Isolated case run | `<task> --tests "*Class.method"` |
| Protected files | `build.gradle(.kts)`, `settings.gradle(.kts)`, `gradle.properties`, `gradlew*`, `libs.versions.toml`, root `gradle/`, `AndroidManifest.xml`, `local.properties`, `src/androidTest/**` |

Gradle's up-to-date check is input based, so a reused passing result is valid evidence. Tests are
run per module; Gradle project paths are taken from the directory layout, so a module whose project
name differs from its directory needs a matching `language.test_command`. Add `--offline` there once
dependencies are cached. Use `language.pass_env` for further variables (e.g. proxies).

## Writing tests the pipeline can check

- Tag each test with its planned case: `@Tag("T1-empty-input")` (JUnit 5, on the function or class),
  or start the backticked name with the id: ``fun `T1-empty-input returns zero`()`` (works with JUnit 4
  and Robolectric).
- A single `assertEquals("literal", actual)` as a direct statement lets Faberflow verify the planned
  expected value; other assertion styles are not matched mechanically, so the reviewer reads them.
- Stubs are `TODO()` bodies, which fail with `kotlin.NotImplementedError` (reported as "not
  implemented"). They are not compiled before plan approval, so a stub that does not compile shows up
  as a compilation error when the builder first runs the tests.

See `faberflow help config` and `faberflow help gates` for the rest.
