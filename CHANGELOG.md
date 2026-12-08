# Changelog

## [0.2.0](https://github.com/ximilian/faberflow/compare/faberflow-v0.2.0...faberflow-v0.2.0) (2026-12-08)


### Features

* **cli:** update commands to use 'faberflow shell' instead of 'workshop shell' ([387bba0](https://github.com/ximilian/faberflow/commit/387bba0160b1ae5cb471d70a350acc49b29552bc))

## [0.2.0](https://github.com/ximilian/faberflow/compare/faberflow-v0.1.0...faberflow-v0.2.0) (2026-12-07)


### Features

* **ci:** add CI workflow for checks, builds, and tests ([df2f2d3](https://github.com/ximilian/faberflow/commit/df2f2d33c701c31e83b2ea9c5fd9251fca07fafa))
* **manifest:** create release-please manifest for versioning ([df2f2d3](https://github.com/ximilian/faberflow/commit/df2f2d33c701c31e83b2ea9c5fd9251fca07fafa))
* **release:** implement automated release process with release-please ([df2f2d3](https://github.com/ximilian/faberflow/commit/df2f2d33c701c31e83b2ea9c5fd9251fca07fafa))
* **workflows:** add security checks with Zizmor and Bandit ([cf3bde3](https://github.com/ximilian/faberflow/commit/cf3bde32c92f567f8c3ac55a1b8f8cdf6efae1fd))


### Documentation

* **changelog:** add initial changelog for version 0.1.0 ([df2f2d3](https://github.com/ximilian/faberflow/commit/df2f2d33c701c31e83b2ea9c5fd9251fca07fafa))
* **README:** update installation instructions and licensing information ([df2f2d3](https://github.com/ximilian/faberflow/commit/df2f2d33c701c31e83b2ea9c5fd9251fca07fafa))
* **RELEASING:** document the release process using release-please ([df2f2d3](https://github.com/ximilian/faberflow/commit/df2f2d33c701c31e83b2ea9c5fd9251fca07fafa))

## 0.1.0

Initial release: deterministic, config-driven SDLC pipeline (LangGraph +
SQLite checkpoints) running a TDD loop per task in isolated git worktrees,
with AST-aware structural merge and Python, Go and Kotlin drivers.
