# Changelog

## [0.2.1](https://github.com/ximilian/faberflow/compare/faberflow-v0.2.0...faberflow-v0.2.1) (2026-12-11)


### Features

* adding sync-base functionality ([eed80bf](https://github.com/ximilian/faberflow/commit/eed80bf5d0d5da0c4fd714566d951b008f900a50))
* **cli:** add suspend option for blocked tasks and update documentation ([8ffbdd0](https://github.com/ximilian/faberflow/commit/8ffbdd0accfdc750dc1fb90f106af14d7c4b0fcc))
* **cli:** update commands to use 'faberflow shell' instead of 'workshop shell' ([387bba0](https://github.com/ximilian/faberflow/commit/387bba0160b1ae5cb471d70a350acc49b29552bc))
* **reset:** archive uncommitted work before resetting worktrees ([48218e8](https://github.com/ximilian/faberflow/commit/48218e890ca8d117234b90d2619ae94d0a56e6a5))
* **uv.lock:** bump faberflow version to 0.2.0 ([c73f5d1](https://github.com/ximilian/faberflow/commit/c73f5d189ee5fbdc1ed05140b36f4bfba5f18796))


### Bug Fixes

* moving sync-base as option for blocked tasks ([8fc02d9](https://github.com/ximilian/faberflow/commit/8fc02d91c1ec283c7e9ceb765d1078dd31d33b9b))
* removing obsolete command ([258d81c](https://github.com/ximilian/faberflow/commit/258d81ccc4de91200bbf2b915f7bac3c95586021))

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
