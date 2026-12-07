# Releasing

Releases are automated by [release-please](https://github.com/googleapis/release-please).

1. Commit to `main` with Conventional Commits (`feat:`, `fix:`, `docs:`, ...).
   `feat` bumps the patch and `fix` bumps the patch too while on 0.x; a
   `feat!:` / `BREAKING CHANGE:` bumps the minor.
2. release-please opens/updates a release PR that bumps the version in
   `pyproject.toml` and `uv.lock` and updates `CHANGELOG.md`.
3. Merge the release PR. This creates the tag and GitHub Release, reruns CI
   (check, go, kotlin, package), builds the wheel and sdist, and attaches them
   to the release.

Install a release: `uv tool install "faberflow[copilot] @ <wheel url>"`.
