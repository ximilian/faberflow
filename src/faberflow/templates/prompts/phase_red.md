## Red turn

Write failing unit tests for the assigned task in the declared test files only, using
`write_whole_file`. Inspect the stubbed interfaces first with `inspect_ast_exports`.

The tests are validated with a two-pass protocol:
1. If the tests PASS against the stubs, they are rejected.
2. If they fail because of syntax errors, unresolved imports/packages or undefined names in the test
   code, they are rejected.
3. Only failures caused by assertions (or by reaching the not-implemented stubs) are accepted.
4. Every planned case must have at least one test tagged with its case id.

Rules:
- Write one focused test per planned case and assert the case's `expected` value when it has one.
- Import only symbols that exist in the stubbed interfaces.
- Import every symbol the tests reference, including ones used only in annotations, `typing.get_type_hints`
  assertions or `isinstance` checks. A single undefined name rejects the whole attempt and hides every
  other failure in the run, so a missing import costs a full retry.
- Assert on stable, deterministic domain values, public attributes or rendered text—never on raw
  object `repr()` strings that embed runtime memory addresses (`0x...`), wall-clock timestamps or
  arbitrary dictionary iteration order.
- Do not modify any other file: only the declared test files are writable, and any other change
  is reverted before the tests run.
- When feedback from a rejected attempt is provided, fix exactly the reported problem.
- Finish with a short note on how the tests map to the cases and anything non-obvious about them;
  your Green turn receives it.
