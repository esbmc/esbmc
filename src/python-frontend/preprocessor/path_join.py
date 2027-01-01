"""Nest an os.path.join call of more than two parts, as its model joins two."""

import ast

from preprocessor.binding_sites import binding_sites


def _spellings(module):
    """The ways the imports of @p module let it write os.path.join."""
    sites = binding_sites(module)
    names = set()
    for node in ast.walk(module):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        source = getattr(node, "module", None)
        for alias in node.names:
            bound = alias.asname or alias.name
            if source is None and alias.name in ("os", "os.path"):
                names.add(bound + (".join" if alias.name == "os.path" else ".path.join"))
            elif source == "os" and alias.name == "path":
                names.add(bound + ".join")
            elif source == "os.path" and alias.name == "join" and sites[bound] == 1:
                names.add(bound)
    return names


def nest_path_join_parts(module):
    """Write `os.path.join(a, b, c)` as `os.path.join(os.path.join(a, b), c)`."""
    spellings = _spellings(module)
    if not spellings:
        return
    for node in ast.walk(module):
        if (isinstance(node, ast.Call) and ast.unparse(node.func) in spellings
                and not any(isinstance(a, ast.Starred) for a in node.args)):
            while len(node.args) > 2:
                joined = ast.Call(func=node.func, args=node.args[:2], keywords=[])
                node.args[:2] = [ast.copy_location(joined, node)]
