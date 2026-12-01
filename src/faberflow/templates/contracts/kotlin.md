# Contract rules (Kotlin / Android)

- `module_path` is a non-test `.kt` file under a Gradle module's `src/main/kotlin` (or `src/main/java`)
  directory. Faberflow derives the `package` line from the directory below `kotlin`/`java`, or from the
  sibling files, for new files. Java sources are never written or stubbed.
- `doc` becomes a leading `//` comment (new files only).
- `imports` entries are Kotlin imports without the keyword: `a.b.C`, `a.b.*` or `a.b.C as D`. List only
  what the declarations reference; Faberflow keeps them sorted and never duplicates one.
- `exports` is not rendered: Kotlin declarations are public unless marked `private`/`internal`. Each
  name must still be declared by the module.
- `code` is one `fun`, `class`, `interface`, `object`, `enum class`, `typealias` or top-level
  `val`/`var`/`const val` declaration. Every function body is exactly `TODO()` (block or `= TODO()`
  form); only members of an `interface`, or `abstract` members, may have no body. A class stub may
  declare constructor parameters, properties and stub members. A property written as
  `val x: T = TODO()` is stubbed as `val x: T get() = TODO()`, so it fails when read instead of
  while its object, file or instance initialises (which would break every existing user of the type).
- A `Type.member` symbol is one `fun` (or property) inserted into the body of `Type`, which must be
  declared in the same contract or already exist in the module. Nested types use `Outer.Inner`.
- Keep Android framework types (`Context`, `View`, `Activity`) out of logic that is meant to be unit
  tested: put that logic behind plain Kotlin classes and pass dependencies through constructors.
- Stubs are not compiled before approval; a compile problem in a stub surfaces when the builder
  first runs the tests. Gradle build files, `AndroidManifest.xml`, `gradle/` and `src/androidTest` are human-owned.
