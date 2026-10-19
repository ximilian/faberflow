# Contract rules (Go)

- `module_path` is a non-test `.go` file. Every file in a directory belongs to the same package;
  Faberflow derives the package name from sibling files (or the directory name) for new files.
- `doc` becomes the package comment (`// Package name ...`); write it on one file per package.
- `imports` entries are import specs: `"pkg/path"` or `alias "pkg/path"`. Go rejects unused imports,
  so list only packages the declarations reference.
- `exports` lists exported (capitalised) names the file must declare; nothing is rendered, since Go
  exports by capitalisation.
- `code` is one `func`, `type`, `const` or `var` declaration (a grouped `const (...)` block counts
  as one). Function and method bodies only call `panic("not implemented")`.
- A `Type.method` symbol is one `func` with a `Type` or `*Type` receiver; it is placed after its type
  when the type is in the same file. Never declare the same name in two files of one package.
- Stubs are compiled with `go build` before approval (the project needs a `go.mod`); tests in the
  same package can then call them.
