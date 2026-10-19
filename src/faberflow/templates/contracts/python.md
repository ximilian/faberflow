# Contract rules (Python)

- `module_path` is a `.py` file; a package is a directory with `__init__.py`.
- `doc` becomes the module docstring (it must not contain `"""`).
- `imports` entries are single statements: `import x` or `from x import a, b`. Faberflow merges
  imports from the same module. Imports are not executed when checking: import only names that
  exist.
- `exports` becomes `__all__`; an existing literal `__all__` is extended. A package facade
  (`__init__.py`) may list names it re-exports through `imports`, with no `symbols`.
- `code` is one `def`, `async def`, `class` or module-level assignment (constant, type alias).
  Function bodies are an optional docstring plus `raise NotImplementedError` (or `...` for protocol
  methods); `pass` is rejected because it silently returns `None`. Class bodies may hold a
  docstring, field annotations, constants and stub methods; dataclass/Enum/Protocol decorators and
  bases are fine when imported.
- A `Type.method` symbol is a single `def` inserted into class `Type`, which must be declared in the
  same contract or already exist in the module.
