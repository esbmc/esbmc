"""AST JSON emission helpers for parser pipeline."""

from __future__ import annotations

import ast
import json
import os
import sys
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

from libs.ast2json import ast2json as ast2json_func

__all__ = [
    "EmitPipelineDeps",
    "JsonEmitterDeps",
    "emit_file_as_json",
    "emit_module_json",
    "generate_ast_json",
]


class ImportResolverLike(Protocol):
    """Structural type for resolver functions consumed by JSON emission."""

    # pylint: disable=missing-function-docstring

    def filter_imports(self, tree: ast.Module) -> ast.Module:
        ...

    def resolve_module_file(self, module_qualname: str, output_dir: str) -> str | None:
        ...


@dataclass(frozen=True)
class JsonEmitterDeps:
    """Dependencies required by AST->JSON emission."""
    import_resolver: ImportResolverLike
    tag_bignum_constants: Callable[[object], None]
    tag_nonfinite_floats: Callable[[object], None]
    annotate_constant_node: Callable[[ast.AST], None] | None = None


@dataclass(frozen=True)
class EmitPipelineDeps:
    """Dependencies for file/module emission wrappers."""
    parse_file: Callable[[str], tuple[ast.AST, object]] | None = None
    generate_ast_json_fn: Callable[..., None] | None = None
    import_resolver: ImportResolverLike | None = None
    emit_file_as_json_fn: Callable[..., None] | None = None


def get_referenced_names(node: ast.AST) -> set[str]:
    """Collect every name *read* inside a definition (``Load`` context).

    This subsumes call targets (``C()``), type annotations (``-> Node``,
    ``x: Tile``), and — crucially — bare reads of module-level globals such as
    a method that reads a module constant. Capturing the last case lets a
    named import (``from mod import C``) carry along the globals ``C``'s methods
    reference, instead of dropping them and failing name resolution at the use
    site (GitHub #4984). Local stores and parameters are in ``Store``/``Param``
    context and are intentionally excluded; only top-level definitions whose
    names match are ever retained by ``_filter_nodes_for_import``, so any
    incidental over-collection is sound (it can only keep a real sibling
    global, never drop one)."""
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    }


def _assign_target_names(target: ast.expr) -> Iterable[str]:
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _assign_target_names(elt)
    elif isinstance(target, ast.Starred):
        yield from _assign_target_names(target.value)


def _node_bound_names(node: ast.stmt) -> set[str]:
    """Top-level binding names introduced by ``node`` (empty for non-bindings)."""
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return {node.name}
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return {node.target.id}
    if isinstance(node, ast.Assign):
        return {n for tgt in node.targets for n in _assign_target_names(tgt)}
    return set()


def _is_module_level_call(node: ast.stmt) -> bool:
    """Whether ``node`` is a call statement, which runs whenever the module is
    imported, whatever names the import binds, and may rebind one of them
    through ``global`` (#13444)."""
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)


def _required_names(tree: ast.Module, elements_to_import) -> set[str]:
    """The imported names, those that the module's call statements read, and
    every top-level name they transitively reference."""
    required = {elem_info.name for elem_info in elements_to_import}
    for node in tree.body:
        if _is_module_level_call(node):
            required |= get_referenced_names(node)
    worklist = list(required)
    while worklist:
        name = worklist.pop()
        for node in tree.body:
            if name not in _node_bound_names(node):
                continue
            for ref in get_referenced_names(node):
                if ref not in required:
                    required.add(ref)
                    worklist.append(ref)
    return required


def _filter_nodes_for_import(tree: ast.Module, elements_to_import) -> list[ast.stmt]:
    """Return the subset of ``tree.body`` selected by ``elements_to_import``.

    Beyond the explicitly imported names, retain every top-level definition or
    global *transitively* referenced by them, computed as a fixpoint over
    ``get_referenced_names``. An imported class whose method reads a module
    global — or calls a sibling helper that itself reads one — keeps that
    global in the emitted body, matching CPython's rule that the global resolves
    against its defining module at call time (GitHub #4984). The closure only
    ever adds nodes, so it cannot drop anything the previous one-hop scan kept.
    A call statement is kept too, with what it reads, since CPython runs it on
    import (#13444)."""
    if not elements_to_import:
        return []

    required = _required_names(tree, elements_to_import)
    filtered_nodes = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (node.name in ("ESBMC_range_has_next_", "ESBMC_range_next_")
                    or node.name in required):
                filtered_nodes.append(node)
        elif isinstance(node, (ast.AnnAssign, ast.Assign)):
            if _node_bound_names(node) & required:
                filtered_nodes.append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)) or _is_module_level_call(node):
            filtered_nodes.append(node)
    return filtered_nodes


def _compute_output_json_path(
    python_filename: str,
    output_dir: str,
    module_qualname: str | None,
) -> str:
    if module_qualname:
        parts = module_qualname.split(".")
        return os.path.join(output_dir, *parts[:-1], f"{parts[-1]}.json")
    if python_filename.endswith('__init__.py'):
        dir_name = os.path.basename(os.path.dirname(python_filename))
        return os.path.join(output_dir, f"{dir_name}.json")
    return os.path.join(output_dir, f"{os.path.basename(python_filename[:-3])}.json")


def _reject_unencodable_string_constants(tree: ast.AST, source_filename: str) -> None:
    """Refuse string literals that cannot cross the parser->converter JSON boundary.

    A surrogate code point is representable in a CPython ``str`` but has no
    UTF-8 encoding, and the C++ reader rejects both transportable spellings: an
    escaped ``\\ud800`` is invalid JSON (nlohmann requires a low surrogate to
    follow), and the WTF-8 byte form is ill-formed UTF-8. Python never combines
    a surrogate pair, so ``"\\ud83d\\ude00"`` is two unencodable code points
    rather than an emoji and is refused the same way. Emitting one aborts the
    parser mid-``json.dump``, so refuse at parse time with a located diagnostic
    rather than crash or emit a silently truncated string.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        try:
            node.value.encode("utf-8")
        except UnicodeEncodeError as err:
            print(f"ERROR: {source_filename}:{getattr(node, 'lineno', '?')}:"
                  f"{getattr(node, 'col_offset', '?')}: string literal contains "
                  f"surrogate code point U+{ord(node.value[err.start]):04X}, which has "
                  "no UTF-8 encoding and is not supported by ESBMC's Python frontend")
            sys.exit(4)


# pylint: disable-next=too-many-arguments
def generate_ast_json(
    tree: ast.Module,
    python_filename: str,
    elements_to_import,
    output_dir: str,
    module_qualname=None,
    *,
    deps: JsonEmitterDeps,
):
    """Generate AST JSON from the given Python AST tree."""
    tree = deps.import_resolver.filter_imports(tree)
    filtered_nodes = _filter_nodes_for_import(tree, elements_to_import)

    emitted_tree = ast.Module(body=filtered_nodes, type_ignores=[]) if filtered_nodes else tree
    _reject_unencodable_string_constants(emitted_tree, python_filename)
    # The converter reads a bytes or complex literal only through these
    # annotations. parser_cli adds them to the entry module; an imported
    # module gets them only here (#13441).
    if deps.annotate_constant_node is not None:
        for node in ast.walk(emitted_tree):
            if isinstance(node, ast.Constant):
                deps.annotate_constant_node(node)
    ast_json = ast2json_func(emitted_tree)
    ast_json["filename"] = python_filename
    ast_json["ast_output_dir"] = output_dir
    deps.tag_bignum_constants(ast_json)
    deps.tag_nonfinite_floats(ast_json)

    json_filename = _compute_output_json_path(python_filename, output_dir, module_qualname)
    os.makedirs(os.path.dirname(json_filename), exist_ok=True)

    with open(json_filename, "w", encoding="utf-8") as json_file:
        # allow_nan=False: a non-finite float json.dump would write as the
        # bare token Infinity/-Infinity/NaN is not JSON, and the C++ reader
        # rejects the whole file with a byte offset rather than a location.
        # tag_nonfinite_floats rewrites every one a Constant carries, so
        # reaching here means a later pass produced one; fail at the source.
        json.dump(ast_json, json_file, indent=4, ensure_ascii=False, allow_nan=False)


def emit_file_as_json(
    filename: str,
    output_dir: str,
    module_qualname: str | None = None,
    elements_to_import=None,
    *,
    deps: EmitPipelineDeps,
) -> None:
    """Generate AST JSON for a source file."""
    if deps.parse_file is None or deps.generate_ast_json_fn is None:
        raise ValueError("EmitPipelineDeps requires parse_file and generate_ast_json_fn")
    tree, _ = deps.parse_file(filename)
    deps.generate_ast_json_fn(
        tree,
        filename,
        elements_to_import,
        output_dir,
        module_qualname=module_qualname,
    )


def emit_module_json(
    module_qualname: str,
    output_dir: str,
    elements_to_import=None,
    *,
    deps: EmitPipelineDeps,
) -> None:
    """Resolve module to file and emit AST JSON."""
    if deps.import_resolver is None or deps.emit_file_as_json_fn is None:
        raise ValueError("EmitPipelineDeps requires import_resolver and emit_file_as_json_fn")
    filename = deps.import_resolver.resolve_module_file(module_qualname, output_dir)
    if filename:
        deps.emit_file_as_json_fn(filename, output_dir, module_qualname, elements_to_import)
