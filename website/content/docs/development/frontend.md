---
title: Creating a Frontend
---


This page guides the development of a new language frontend for ESBMC.

**1. No Centralized AST-to-GOTO Translation:** ESBMC has no central component that takes an abstract syntax tree (AST) and converts it to a GOTO program. Each frontend walks its own AST and builds the GOTO program itself. For example, the Python frontend reads the AST of `x: int = 10` as JSON:

```json
{
    "_type": "AnnAssign",
    "annotation": {
        "_type": "Name",
        "col_offset": 2,
        "ctx": {
            "_type": "Load"
        },
        "end_col_offset": 5,
        "end_lineno": 1,
        "id": "int",
        "lineno": 1
    },
    "target": {
        "_type": "Name",
        "col_offset": 0,
        "ctx": {
            "_type": "Store"
        },
        "end_col_offset": 1,
        "end_lineno": 1,
        "id": "x",
        "lineno": 1
    },
    "value": {
        "_type": "Constant",
        "col_offset": 8,
        "end_col_offset": 10,
        "end_lineno": 1,
        "kind": null,
        "lineno": 1,
        "n": 10,
        "s": 10,
        "value": 10
    }
}
```

and `esbmc assign.py --goto-functions-only` shows the GOTO code it produces. The module body is placed in `python_user_main`, which `__ESBMC_main` calls after the Python models are initialised (output trimmed):

````C
python_user_main (python_user_main):
        // 122 file assign.py line 1 column 0
        ASSIGN x=10;
        // 123 no location
        END_FUNCTION
````

Note that the Jimple frontend has an [entry point](https://github.com/esbmc/esbmc/blob/master/src/jimple-frontend/jimple-converter.cpp) to convert to GOTO, which can serve as an example.

`jimple_file::to_exprt` in [`src/jimple-frontend/AST/jimple_file.cpp`](https://github.com/esbmc/esbmc/blob/master/src/jimple-frontend/AST/jimple_file.cpp) converts the AST of one file (Jimple has one class per file).

Lastly, the frontend must add an entry point: `jimple_languaget::setup_main` in [`src/jimple-frontend/jimple-language.cpp`](https://github.com/esbmc/esbmc/blob/master/src/jimple-frontend/jimple-language.cpp) builds `__ESBMC_main` around the program's `main`.

**2. Main Interface – languaget:** The key interface to handle source file processing and GOTO program generation is the [languaget](https://github.com/esbmc/esbmc/blob/master/src/util/lang/language.h) class. Every frontend in ESBMC, including C/C++, Python, and Jimple, implements this interface. When creating a new frontend, you'll need to develop your implementation of this interface to handle the input language and generate the corresponding GOTO program.

**3. Using ASTs from Other Frontends:** If your new frontend involves generating an AST (Abstract Syntax Tree), reviewing the existing implementations of the [Python](https://github.com/esbmc/esbmc/tree/82b3069a567dafd299f7f0d3916388a0c5cedb06/src/python-frontend) and [Jimple](https://github.com/esbmc/esbmc/tree/82b3069a567dafd299f7f0d3916388a0c5cedb06/src/jimple-frontend) frontends might be helpful. These provide examples of translating AST nodes to GOTO instructions within ESBMC. For reference, see the [Jimple Frontend Pull Request](https://github.com/esbmc/esbmc/pull/503).

**4. Required Implementation Files:** In the case of integrating a frontend for a new programming language, you'll need to follow the file structure and functionality of the existing C/C++ frontend. Specifically, you should implement the following files:

* [_clang_c_language:_](https://github.com/esbmc/esbmc/blob/82b3069a567dafd299f7f0d3916388a0c5cedb06/src/clang-c-frontend/clang_c_language.h) Handles language-specific operations and the integration with ESBMC's core analysis engine.
* [_clang_c_convert:_](https://github.com/esbmc/esbmc/blob/82b3069a567dafd299f7f0d3916388a0c5cedb06/src/clang-c-frontend/clang_c_convert.h) Converts AST nodes into GOTO instructions.
* [_clang_c_adjust:_](https://github.com/esbmc/esbmc/blob/82b3069a567dafd299f7f0d3916388a0c5cedb06/src/clang-c-frontend/clang_c_adjust.h) Performs final adjustments on the GOTO program, ensuring it conforms to the desired execution model and constraints.

**5. Additional Considerations**

* _Symbol Table:_ In ESBMC, a program consists of a symbol table and functions. This information is stored inside a [`contextt` class](https://github.com/esbmc/esbmc/blob/master/src/util/symtab/context.h).

* _Build System:_ Ensure your new frontend is included in the CMake build system. You must modify [CMakeLists.txt](https://github.com/esbmc/esbmc/blob/82b3069a567dafd299f7f0d3916388a0c5cedb06/src/CMakeLists.txt) to register the new language and its dependencies.

* [_SMT Solvers:_](https://github.com/esbmc/esbmc/tree/82b3069a567dafd299f7f0d3916388a0c5cedb06/src/solvers) ESBMC supports various state-of-the-art SMT solvers (e.g., Z3, Boolector), so ensure your frontend generates GOTO programs compatible with these backends.
* [_Testing:_](https://github.com/esbmc/esbmc/tree/82b3069a567dafd299f7f0d3916388a0c5cedb06/regression) Once implemented, extensive testing is required. You can leverage ESBMC’s existing regression test suite to check the correctness of the GOTO generation and validation processes.

**6. Development Resources**

* The existing frontends under [`src/`](https://github.com/esbmc/esbmc/tree/master/src) (`clang-c-frontend`, `clang-cpp-frontend`, `python-frontend`, `jimple-frontend`, `solidity-frontend`, `ld-frontend`, `rust-frontend`) are the reference implementations.

* Discussions and open pull requests on GitHub record ongoing work on new language support.