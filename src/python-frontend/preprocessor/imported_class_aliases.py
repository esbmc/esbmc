"""Read a class that a `from` import binds under another name by its own name (#13184).

`from lib import C as D` binds `D` to the class `C` of lib, but the converter finds a class only
by the name its module gives it, so `D()` reached no constructor and `D().m()` no method. Where
the import is the only binding of `D` and the program names `C` nowhere, reading each `D` as `C`
and importing `C` by its own name means the same.
"""

import ast
import os

from preprocessor.binding_sites import binding_sites


def _module_classes(program_dir, dotted):
    """The names of the classes that the module `dotted` next to the program defines at top
    level."""
    base = os.path.join(program_dir, *dotted.split("."))
    for path in (base + ".py", os.path.join(base, "__init__.py")):
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as src:
                tree = ast.parse(src.read())
        except (OSError, SyntaxError, UnicodeDecodeError):
            return set()
        return {s.name for s in tree.body if isinstance(s, ast.ClassDef)}
    return set()


def _from_import_aliases(module):
    """Each module that a top-level absolute `from` import of `module` names, with each alias of
    the import."""
    for stmt in module.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
            for alias in stmt.names:
                yield stmt.module, alias


def _renames(alias, sites, named):
    """Whether the import `alias` binds its name under another, which nothing else in the program
    binds, while the program names the original nowhere."""
    return (alias.asname is not None and sites[alias.asname] == 1 and not sites[alias.name]
            and alias.name not in named)


def unalias_imported_classes(module, path):
    """Import by its own name each class of a module next to the program that a top-level
    `from` import in `module`, the program at `path`, binds under another name."""
    program_dir = os.path.dirname(os.path.abspath(path))
    sites = binding_sites(module)
    named = {n.id for n in ast.walk(module) if isinstance(n, ast.Name)}
    renamed = {}
    for imported, alias in _from_import_aliases(module):
        if (_renames(alias, sites, named) and alias.name not in renamed.values()
                and alias.name in _module_classes(program_dir, imported)):
            renamed[alias.asname] = alias.name
            alias.asname = None
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and node.id in renamed:
            node.id = renamed[node.id]
