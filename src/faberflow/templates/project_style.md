# Project Style Guide

These guidelines are injected into every Faberflow agent prompt.

- Prefer small, pure functions with explicit types.
- Name things for what they mean in the domain, not how they are implemented.
- Keep modules cohesive; avoid circular dependencies.
- Every public function has a one-line docstring/comment describing its contract.
- Tests are deterministic: no network, no wall-clock dependencies, no random seeds without fixing them.
