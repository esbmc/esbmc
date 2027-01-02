#!/usr/bin/env python3
"""Compile the Python frontend's parser when ESBMC is built.

A run materialises the parser's sources in a new directory and executes them
with the python3 it finds, which compiled every imported module again. Bundling
the bytecode beside the sources, under the names the import system looks for,
lets that import read it instead.

The bytecode is hash-checked (PEP 552): the import compares the hash of the
source with the one stored, so a source that differs is compiled as before. An
interpreter of another version looks for another file name, or finds another
magic number, and compiles as before too. A module that does not compile here
leaves an empty file, which an import also ignores.

  python3 -B scripts/parser_bytecode.py <python-frontend dir> <output dir> <module.py>...

writes <output dir>/<package>/__pycache__/<module>.<cache tag>.pyc for each
module path, relative to the frontend directory.
"""

import os
import py_compile
import sys


def target(module):
    """Where the import system looks for `module`'s bytecode."""
    directory, name = os.path.split(module)
    stem = os.path.splitext(name)[0]
    return os.path.join(directory, "__pycache__", f"{stem}.{sys.implementation.cache_tag}.pyc")


def compile_module(root, output, module):
    """Write `module`'s bytecode; an empty file if it does not compile."""
    destination = os.path.join(output, target(module))
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    try:
        py_compile.compile(os.path.join(root, module),
                           cfile=destination,
                           dfile=module,
                           doraise=True,
                           optimize=0,
                           invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
    except (py_compile.PyCompileError, OSError) as error:
        print(f"parser_bytecode: {module} not compiled: {error}", file=sys.stderr)
        with open(destination, "wb"):
            pass


def main(argv):
    root, output, *modules = argv
    for module in modules:
        compile_module(root, output, module)


if __name__ == "__main__":
    main(sys.argv[1:])
