# libc++ model checks

Set `ENABLE_REGRESSION=ON` and `ENABLE_LIBCXX_TESTS=ON` to register the suite.
The libc++ option defaults to off. The Python interpreter
used for regression tests needs PyYAML (see `scripts/python-requirements.txt`).
With `DOWNLOAD_DEPENDENCIES=ON`, CMake fetches the pinned libc++ 21.1.3 archive.
For offline builds set
`FETCHCONTENT_SOURCE_DIR_LIBCXX_TESTS` to an absolute path containing
`test/std` and `test/support`.

Run from a configured build directory after building the esbmc target.

```sh
ctest -L '^libcxx$' --output-on-failure -j8
ctest -L '^libcxx-cxx17$' --output-on-failure -j8
ctest -R '^regression/libcxx/cxx20/strings/' --output-on-failure
```

Discovery includes every `*.pass.cpp` and `*.fail.cpp` under `test/std`.
It applies language restrictions from the pinned suite's `UNSUPPORTED`
and `REQUIRES` directives for C++11, 14, 17, 20, 23 and 26.
C++03 is omitted because libc++ exposes C++11 extensions in that mode.
Other lit features, platform requirements, custom flags and `XFAIL` are ignored.
The 339 `*.verify.cpp` files are omitted because they check specific diagnostics
such as `expected-error` and `expected-warning` rather than a single exit status.

Linux PRs run C++11 and C++23. The weekly job runs all six standards.
To select modes locally, pass e.g. `'-DLIBCXX_TEST_STANDARDS=11;23'` to CMake.

ESBMC's `--parse-only` uses its own model headers and libc++'s test helpers.
A positive case must parse successfully. A negative case must return frontend
error code 6. Any compilation error counts, including unrelated missing
headers. A timeout or crash fails either kind of test. No test is linked,
executed or sent to a solver. A successful parse of a runtime test says
nothing about the outcome of runtime assertions.

## Exclusions

Each entry in `excluded.yaml` lists exact paths relative to `test/std`.
Omit `standards` to skip all applicable modes.
For example, to exclude only the C++20 and later modes of one test:

```yaml
- reason: Missing std::u8string
  standards: [20, 23, 26]
  tests:
    - strings/string.classes/typedefs.compile.pass.cpp
```

Reconfigure with `-DLIBCXX_RUN_EXCLUDED=ON` to run the complete matrix,
including known failures. Remove resolved exclusions and configure with
`-DLIBCXX_RUN_EXCLUDED=OFF` to restore the default suite.
