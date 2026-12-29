"""Stdlib detection in the import resolver (parser/import_resolver.py).

A stdlib module must not be converted as user code, wherever the interpreter
is installed: a conda env or /usr/lib64 matched none of the fixed path
prefixes, so functools.py was converted and refused (#11174).
"""
import functools
import os
import pathlib
import sys
import sysconfig

PARSER = pathlib.Path(__file__).resolve().parents[2] / "src" / "python-frontend" / "parser"
sys.path.insert(0, str(PARSER))

import import_resolver  # pylint: disable=wrong-import-position


def test_running_interpreter_stdlib_is_standard_library():
    assert import_resolver._is_standard_library_file(functools.__file__)  # pylint: disable=protected-access
    stdlib = sysconfig.get_paths()["stdlib"]
    assert import_resolver._is_standard_library_file(  # pylint: disable=protected-access
        os.path.join(stdlib, "collections", "__init__.py"))


def test_user_file_is_not_standard_library(tmp_path):
    user_file = tmp_path / "lib.py"
    user_file.write_text("x = 1\n")
    assert not import_resolver._is_standard_library_file(str(user_file))  # pylint: disable=protected-access
