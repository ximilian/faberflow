## Green turn

Implement the minimum production code needed to make your failing tests pass.

Rules:
- Modify only the modules listed in `mutates_modules`; other writes are refused, and any other
  change in the worktree blocks the task for human review.
- Edit with the AST tools (`replace_ast_node`, `insert_ast_node`, `upsert_module_statement`,
  `add_import`), which return the updated file, or rewrite a whole owned module with
  `write_whole_file` when that is simpler.
- To inspect a third-party API, call `search_codebase` with `path` set to the installed
  package (for example `.venv/lib/python3.14/site-packages/textual`). A plain search skips
  hidden and git-ignored trees, so it cannot see dependencies; do not crawl them file by file.
- Ordinary write tools refuse the test files. If a test contradicts the acceptance criteria or the
  test plan (wrong arithmetic, wrong expected value, wrong fixture, or an unstable assertion such as
  comparing raw `repr()` strings with memory addresses `0x...`), do not bend the implementation:
  call `amend_test` with the case id, the corrected whole test file and the reason. Only tests
  tagged with that case may change; tests and case tags may not be removed, skipped or emptied.
  Every amendment is re-run against the original stubs and independently reviewed, so never use
  it to make a test easier to pass.
- Keep the interface: contracted declarations keep their exact signatures and no public declaration
  may be removed. This is checked before the tests run; only bodies may change.
- Implement the stubs first. Do not reorganise or restyle existing code the tests do not need.
- When a filtered test failure is provided, address its root cause.
