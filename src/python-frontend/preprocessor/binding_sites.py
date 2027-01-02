"""Queries over a module's AST that the preprocessor passes share."""

import ast
from collections import Counter


def binding_sites(module_node, nodes=None):
    """How many places anywhere in *module_node*, or among *nodes* only, bind
    or declare each name."""
    sites = Counter()
    for n in ast.walk(module_node) if nodes is None else nodes:
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            sites[n.id] += 1
        elif isinstance(n, ast.alias):
            sites[n.asname or n.name.split(".")[0]] += 1
        elif isinstance(n, ast.arg):
            sites[n.arg] += 1
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            sites.update(n.names)
        elif isinstance(getattr(n, "name", None), str):
            sites[n.name] += 1
        elif isinstance(n, ast.MatchMapping) and n.rest:
            sites[n.rest] += 1
    return sites


def stored_names(stmts):
    """The names that `stmts` bind by a plain name, in any scope."""
    return {
        n.id
        for s in stmts
        for n in ast.walk(s) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
    }


def is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def is_read(node, name):
    return is_name(node, name) and isinstance(node.ctx, ast.Load)


def mentions(tree, name):
    """Whether `tree` holds an `ast.Name` for `name`, in any context."""
    return any(is_name(n, name) for n in ast.walk(tree))


def names_in(tree):
    """The names that `tree` holds an `ast.Name` for, in any context."""
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def name_loads(tree, name):
    """Every read of `name` under `tree`, nested scopes included."""
    return [n for n in ast.walk(tree) if is_read(n, name)]


def read_counts(tree):
    """How many times `tree` reads each name, nested scopes included."""
    return Counter(n.id for n in ast.walk(tree)
                   if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))


def has_star_import(module):
    return any(
        isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
        for n in ast.walk(module))


def has_yield(tree):
    """Whether `tree` holds a yield, nested functions included."""
    return any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(tree))


def classes_by_name(module):
    """The classes `module` defines at top level, by name."""
    return {s.name: s for s in module.body if isinstance(s, ast.ClassDef)}


def abc_names(module):
    """The names that `module` imports `abc.ABC` under at top level."""
    return {
        a.asname or a.name
        for s in module.body if isinstance(s, ast.ImportFrom) and s.module == "abc" for a in s.names
        if a.name == "ABC"
    }


def parent_map(tree):
    """The parent of each node under `tree`, by the node's id."""
    return {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
