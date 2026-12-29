"""Import resolution helpers for python-frontend parser orchestration."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import sys
import sysconfig
from collections import Counter
from dataclasses import dataclass
from types import ModuleType, new_class
from typing import Callable, TypeAlias, TypedDict

try:
    # pylint: disable=deprecated-module  # `parser` also names a removed stdlib module
    from .class_collision import separate_colliding_classes
    from .nested_class_imports import qualify_imported_nested_classes
except ImportError:
    from class_collision import separate_colliding_classes
    from nested_class_imports import qualify_imported_nested_classes

__all__ = [
    "ResolverCallbacks",
    "detect_and_process_submodules",
    "emit_module_json",
    "filter_imports",
    "is_imported_model",
    "process_collected_imports",
    "process_imports",
    "reset_state",
    "resolve_module_file",
    "rewrite_relative_import",
    "split_submodule_imports",
]


class ModuleImportInfo(TypedDict):
    """Per-module import aggregation used for deferred JSON emission."""
    import_all: bool
    specific_names: set[str]


ParseFileCanonicalisedFn: TypeAlias = Callable[[str], tuple[ast.AST, object]]
RewriteRelativeImportFn: TypeAlias = Callable[[ast.ImportFrom, str | None], None]
SnapshotExportsFn: TypeAlias = Callable[[object], tuple[set[str], dict[str, str], set[str] | None]]
ParsedTreeState: TypeAlias = dict[str, tuple[ast.AST, str, object]]
PropagateRangeAliasesFn: TypeAlias = Callable[[ParsedTreeState], None]
GenerateAstJsonFn: TypeAlias = Callable[[ast.AST, str, object, str, str | None], None]

import_aliases: dict[str, str] = {}
module_imports: dict[str, ModuleImportInfo] = {}
module_exports: dict[str, tuple[set[str], dict[str, str], set[str] | None]] = {}
_reported_cycles: set[tuple[str, ...]] = set()
_reported_resolution_failures: set[tuple[str, str, str]] = set()
_reported_unmodelled: set[str] = set()
_unmodelled_modules: dict[str, ModuleType] = {}
_raising_modules: set[str] = set()


@dataclass(frozen=True)
class ResolverCallbacks:
    """Parser-owned callbacks injected into resolver fixed-point routines."""
    parse_file_canonicalised: ParseFileCanonicalisedFn
    rewrite_relative_import: RewriteRelativeImportFn
    snapshot_exports: SnapshotExportsFn
    propagate_range_aliases: PropagateRangeAliasesFn
    generate_ast_json: GenerateAstJsonFn


def reset_state() -> None:
    """Reset resolver global state for a fresh parser run."""
    import_aliases.clear()
    module_imports.clear()
    module_exports.clear()
    _reported_cycles.clear()
    _reported_resolution_failures.clear()
    _reported_unmodelled.clear()
    _unmodelled_modules.clear()
    _raising_modules.clear()
    imported_signature_sources.clear()
    default_helper_exports.clear()


def _resolver_error(detail: str) -> None:
    print(f"ERROR: {detail}")


def _resolver_warning(detail: str) -> None:
    print(f"WARNING: {detail}")


def _node_location(node: ast.AST) -> str:
    line = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    if line is None or col is None:
        return "?:?"
    return f"{line}:{col}"


def _mark_import_resolution(
    node: ast.AST,
    ok: bool,
    full_path: str | None = None,
    reason: str | None = None,
) -> None:
    node.full_path = full_path
    node.module_not_found = not ok
    node.module_resolution_reason = reason


_SV_VERIFIER = "_sv_verifier"


def _has_model_file(module_name: str, output_dir: str) -> bool:
    """Whether a model stands in for this exact module.

    The dotted name matters: `_emit_model_jsons` emits one JSON per
    `models/*.py`, so a model for `string` says nothing about
    `string.templatelib`, which the converter would then look for in vain.
    """
    base = os.path.join(output_dir, "models", *module_name.split("."))
    return os.path.exists(base + ".py") or os.path.exists(os.path.join(base, "__init__.py"))


def _warn_unmodelled_module(module_name: str) -> None:
    if module_name in _reported_unmodelled:
        return
    _reported_unmodelled.add(module_name)
    _resolver_warning(f"no operational model for module '{module_name}'; "
                      "its names will be unresolved")


def _warn_module_file_not_found(module_name: str) -> None:
    """Warn unless `_warn_unmodelled_module` already named this module."""
    if module_name in _reported_unmodelled:
        return
    _resolver_warning(f"{module_name} module-file-not-found")


def _warn_resolution_failure(module_name: str, node: ast.AST, reason: str) -> None:
    location = _node_location(node)
    key = (module_name, reason, location)
    if key in _reported_resolution_failures:
        return
    _reported_resolution_failures.add(key)
    _resolver_warning(f"{module_name} resolution-failed: {reason} at {location}")


def _is_imported_model(module_name: str) -> bool:
    models = {
        "math",
        "cmath",
        "os",
        "numpy",
        "esbmc",
        "decimal",
        "collections",
        "dataclasses",
        "heapq",
        "io",
        "typing",
        "time",
        "threading",
        "queue",
        "torch",
        "sklearn",
        "unittest",
        "sys",
        "subprocess",
        "array",
        "esbmc_bytearray",
        "esbmc_bytes",
        "operator",
    }
    return module_name in models


def is_imported_model(module_name: str) -> bool:
    """Public helper for parser-side checks against the modeled modules set."""
    return _is_imported_model(module_name)


def _is_unsupported_module(module_name: str) -> bool:
    return module_name in {"blah"}


def _is_testing_framework(module_name: str) -> bool:
    return module_name in {"pytest"}


def _base_module_name(module_name: str) -> str:
    return module_name.split(".")[0]


def _interpreter_stdlib_dirs() -> tuple[str, ...]:
    """The stdlib directories of the interpreter running the parser, which is
    the one ESBMC verifies against, wherever it is installed (#11174)."""
    paths = sysconfig.get_paths()
    return tuple(
        os.path.join(os.path.abspath(paths[key]), "") for key in ("stdlib", "platstdlib")
        if paths.get(key))


def _is_standard_library_file(filename: str) -> bool:
    if filename.startswith(_interpreter_stdlib_dirs()):
        return True

    stdlib_paths = [
        '/usr/lib/python',
        '/usr/local/lib/python',
        '/Library/Frameworks/Python.framework',
        '/opt/homebrew/Cellar/python',
        '/usr/local/Cellar/python',
        '/opt/conda/lib/python',
    ]
    if any(filename.startswith(path) for path in stdlib_paths):
        return True

    pyenv_root = os.environ.get('PYENV_ROOT', os.path.expanduser('~/.pyenv'))
    if pyenv_root and filename.startswith(pyenv_root):
        if '/versions/' in filename and '/lib/python' in filename:
            return True

    if filename.startswith(os.path.expanduser('~/miniconda3/lib/python')) or \
       filename.startswith(os.path.expanduser('~/anaconda3/lib/python')):
        return True

    return False


def _normalize_existing_path(path: str | None) -> str | None:
    if not path:
        return None
    absolute = os.path.abspath(path)
    if not os.path.exists(absolute):
        return None
    return absolute


def _module_filename(module: ModuleType | str | None) -> str | None:
    candidate = module if isinstance(module, str) else getattr(module, "__file__", None)
    normalized = _normalize_existing_path(candidate)
    if not normalized:
        return None
    if _is_standard_library_file(normalized):
        return None
    return normalized


def import_module_by_name(
    module_name: str,
    output_dir: str,
) -> ModuleType | str | None:
    """Resolve an import target to a module object or model-file path."""
    if _is_unsupported_module(module_name):
        _resolver_error(f"\"import {module_name}\" is not supported")
        sys.exit(3)

    base_module = _base_module_name(module_name)

    if _is_testing_framework(base_module):
        return None
    if _is_imported_model(base_module):
        parts = module_name.split(".")
        model_dir = os.path.join(output_dir, "models")
        path = os.path.join(model_dir, *parts) + ".py"

        if not os.path.exists(path):
            path = os.path.join(model_dir, *parts, "__init__.py")

        normalized = _normalize_existing_path(path)
        if normalized is None:
            # Dotted model names can denote attributes/functions from a base
            # model module (e.g. math.isnan), not real submodules on disk.
            # Keep top-level model misses loud, but skip nested misses quietly
            # so attribute-based model usage does not emit false path errors.
            if "." not in module_name:
                _resolver_error(f"expected model file at '{path}'")
            return None
        return normalized

    try:
        module = importlib.import_module(module_name)
        return module
    except ImportError:
        if "." in module_name:
            parent = ".".join(module_name.split(".")[:-1])
            try:
                return importlib.import_module(parent)
            except ImportError:
                pass

        if module_name == _SV_VERIFIER:
            # BenchExec cloud workers receive only the task's own files, so the
            # benchmark set's _sv_verifier.py may be absent (#9796).
            stub = _normalize_existing_path(os.path.join(output_dir, "stubs", _SV_VERIFIER + ".py"))
            if stub is not None:
                return stub

        # Keep legacy error text: regression tests assert this exact line.
        _resolver_error(f"Module '{module_name}' not found.")
        return None
    except SyntaxError as exc:
        # Importing compiles the module, so a source ESBMC cannot parse
        # escapes here and not as an ImportError. It reached the user as a raw
        # CPython traceback naming files inside the extracted temp directory,
        # gone by the time anyone reads them (#7678). Non-UTF-8 source arrives
        # here too: CPython reports it as a SyntaxError carrying the decode
        # error.
        _resolver_warning(f"{module_name} module-parse-failed: {exc}")
        return None
    except Exception as exc:  # pylint: disable=broad-except
        # Importing also *runs* the module body, so anything it raises escapes
        # the same way. The module parsed; it failed executing, so the reason
        # must not claim otherwise.
        _resolver_warning(f"{module_name} module-import-failed: {exc}")
        return _raising_module_file(module_name)


def _raising_module_file(module_name: str) -> str | None:
    """The source of a module whose body raised on import, located without running it.

    What the body raises is the program's behaviour, so the body must still
    be converted (#10223).
    """
    try:
        spec = importlib.util.find_spec(module_name)
    except Exception:  # pylint: disable=broad-except
        return None
    if spec is None:
        return None
    _raising_modules.add(module_name)
    return spec.origin


def _collect_import_targets(
    node: ast.Import | ast.ImportFrom, ) -> tuple[list[str], list[ast.alias] | None]:
    if isinstance(node, ast.Import):
        module_names: list[str] = []
        for alias_node in node.names:
            module_name = alias_node.name
            alias = alias_node.asname or module_name
            import_aliases[alias] = module_name
            module_names.append(module_name)
        return module_names, None

    module_name = node.module
    # `from pkg import X` does not bind `pkg` in local scope, so do not
    # register `pkg` as an alias. Registering it would make expressions
    # like `pkg.attr` inside function scopes collide with local variables
    # named `pkg` (shadowing regressions such as import_shadowed_by_param).
    module_names = [module_name] if module_name else []
    imported_elements = None if any(a.name == '*' for a in node.names) else node.names
    return module_names, imported_elements


def _refuse_sklearn_module_import(node: ast.Import | ast.ImportFrom, module_name: str) -> None:
    """The scikit-learn model binds estimators imported by name from their
    module, not the modules themselves."""
    if _base_module_name(module_name) == "sklearn" and (isinstance(node, ast.Import)
                                                        or module_name == "sklearn"):
        _resolver_error("scikit-learn is supported only as \"from sklearn.<module> import "
                        "<estimator>\", e.g. \"from sklearn.linear_model import "
                        "LinearRegression\"")
        sys.exit(3)


def process_imports(node: ast.Import | ast.ImportFrom,
                    output_dir: str,
                    module_level: bool = False) -> None:
    """Collect import targets and attach best-effort resolution metadata.

    `module_level` says `node` is a statement of its module's body.
    """
    module_names, imported_elements = _collect_import_targets(node)
    if not module_names:
        return

    # `import_module_name` in python_converter.cpp resolves an `import a, b`
    # node to its first name alone, so only that name decides whether the node
    # is convertible; flagging it for `b` would drop `a` too.
    converter_target = module_names[0]

    for module_name in module_names:
        _refuse_sklearn_module_import(node, module_name)
        if module_name not in module_imports:
            module_imports[module_name] = {'import_all': False, 'specific_names': set()}

        if imported_elements is None:
            module_imports[module_name]['import_all'] = True
        else:
            for elem in imported_elements:
                module_imports[module_name]['specific_names'].add(elem.name)

        module = import_module_by_name(module_name, output_dir)
        # The converter runs a module's body in place of a module-level import
        # only, and a `from` import of named elements emits only those, so
        # anywhere else its exception would be lost.
        if module_name in _raising_modules and not (module_level and imported_elements is None):
            module = None
        if module is None:
            _warn_resolution_failure(module_name, node, "module-not-found")
            _mark_import_resolution(node, ok=False, reason="module-not-found")
            continue
        filename = _module_filename(module)
        if filename is None:
            # Importable under CPython, no AST to emit, no model standing in
            # for it: nothing to convert (#7674). Not `module_not_found` --
            # that flag statically selects an `except ImportError` branch.
            if not _has_model_file(module_name, output_dir):
                _warn_unmodelled_module(module_name)
                _unmodelled_modules[module_name] = module
                if module_name == converter_target:
                    node.module_unmodelled = True
            continue
        _mark_import_resolution(node, ok=True, full_path=filename)


def _bound_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        names = [] if isinstance(node.ctx, ast.Load) else [node.id]
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names = [node.name]
    elif isinstance(node, ast.arg):
        names = [node.arg]
    elif isinstance(node, ast.alias):
        names = [(node.asname or node.name).split(".")[0]]
    elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        names = [node.name]
    elif isinstance(node, ast.MatchMapping):
        names = [node.rest]
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        names = node.names
    else:
        names = []
    return [name for name in names if name]


def _unmodelled_import_bindings(stmts: list[ast.stmt]) -> dict[str, object]:
    """The object each import in `stmts` of a module with no model binds."""
    objects: dict[str, object] = {}
    for stmt in stmts:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name in _unmodelled_modules and (alias.asname or "." not in alias.name):
                    objects[alias.asname or alias.name] = _unmodelled_modules[alias.name]
        elif isinstance(stmt, ast.ImportFrom) and stmt.module in _unmodelled_modules:
            module = _unmodelled_modules[stmt.module]
            for alias in stmt.names:
                if hasattr(module, alias.name):
                    objects[alias.asname or alias.name] = getattr(module, alias.name)
    return objects


def _mark_unmodelled_classes(tree: ast.Module) -> None:
    """Mark each class base, and each annotation of a top-level function,
    method or variable, that CPython resolves to a class of a module with no
    model. The converter has no such class to derive from and skips it
    (#9161), which is sound only once CPython would create the class: it
    evaluates the bases when the definition runs."""
    bound = Counter(name for node in ast.walk(tree) for name in _bound_names(node))

    def resolve(node: ast.expr, objects: dict[str, object]) -> object:
        if isinstance(node, ast.Name):
            return objects.get(node.id) if bound[node.id] == 1 else None
        if isinstance(node, ast.Attribute):
            owner = resolve(node.value, objects)
            value = None if owner is None else getattr(owner, node.attr, None)
            # A submodule is an attribute only if something imported it, which
            # may be the parser itself rather than the program.
            return None if isinstance(value, ModuleType) else value
        return None

    def mark_annotations(stmts: list[ast.stmt], objects: dict[str, object]) -> None:
        for annotation, expr in _annotations(stmts):
            if isinstance(resolve(expr, objects), type):
                annotation.unmodelled_class = True

    def mark_calls(objects: dict[str, object]) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(resolve(node.func, objects), type):
                node.unmodelled_class = True

    # Refusing a call is sound whatever the name is bound to when it runs.
    mark_calls(_unmodelled_import_bindings(tree.body))

    # A top-level definition only, after the imports: CPython raises NameError
    # for a name read before its import has run, and a star import may rebind
    # it.
    for index, stmt in enumerate(tree.body):
        before = tree.body[:index]
        if _has_star_import(before):
            continue
        objects = _unmodelled_import_bindings(before)
        if not isinstance(stmt, ast.ClassDef):
            mark_annotations([stmt], objects)
            continue
        if stmt.keywords:
            continue
        mark_annotations(stmt.body, objects)
        bases = [resolve(base, objects) for base in stmt.bases]
        if not bases or not all(isinstance(base, type) for base in bases):
            continue
        if _can_create_class(stmt.name, bases):
            for base in stmt.bases:
                base.unmodelled_class = True


def _annotations(stmts: list[ast.stmt]) -> list[tuple[ast.expr, ast.expr]]:
    """Each parameter, return and variable annotation of `stmts` spelled as a
    name, with the expression it spells. A string annotation is never
    evaluated."""
    annotations = []
    for stmt in stmts:
        if isinstance(stmt, ast.AnnAssign):
            annotations.append(stmt.annotation)
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = stmt.args
        params = args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]
        annotations += [param.annotation for param in params if param is not None]
        annotations.append(stmt.returns)
        annotations += [n.annotation for n in ast.walk(stmt) if isinstance(n, ast.AnnAssign)]
    found = []
    for annotation in filter(None, annotations):
        expr = annotation
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                expr = ast.parse(annotation.value.strip(), mode="eval").body
            except SyntaxError:
                continue
        if isinstance(expr, (ast.Name, ast.Attribute)):
            found.append((annotation, expr))
    return found


def _has_star_import(stmts: list[ast.stmt]) -> bool:
    return any(isinstance(s, ast.ImportFrom) and any(a.name == "*" for a in s.names) for s in stmts)


def _can_create_class(name: str, bases: list) -> bool:
    """Whether CPython can create class `name` over `bases`."""
    # What can still fail: an MRO conflict, a base that cannot be subclassed,
    # a raising __init_subclass__.
    try:
        new_class(name, tuple(bases))
    except Exception:  # pylint: disable=broad-except
        return False
    return True


def _is_submodule_import(package_name: str, name: str) -> bool:
    """Whether `from package_name import name` binds the submodule `package_name.name`."""
    if _is_imported_model(_base_module_name(package_name)):
        return False
    try:
        package = importlib.import_module(package_name)
    except Exception:  # pylint: disable=broad-except
        # process_imports reports an unimportable module.
        return False
    if not hasattr(package, "__path__"):
        return False
    qualname = f"{package_name}.{name}"
    # CPython reads the package attribute first; only a missing one, or the
    # submodule itself, falls through to importing `package_name.name`.
    attr = getattr(package, name, None)
    # type(), not getattr or isinstance: a proxy object may raise on any
    # attribute read (#9311).
    is_submodule = issubclass(type(attr), ModuleType) and attr.__name__ == qualname
    if attr is not None and not is_submodule:
        return False
    try:
        spec = importlib.util.find_spec(qualname)
    except (ImportError, ValueError):
        return False
    return spec is not None and _module_filename(spec.origin) is not None


def _reexport_origin(module_name: str, name: str) -> tuple[str, str] | None:
    """The (module, name) that `module_name` binds `name` to with a top-level `from` import.

    Only the last such import counts, and only when `name` still holds what
    it imported once the module has run.
    """
    if _is_imported_model(_base_module_name(module_name)):
        return None
    try:
        module = importlib.import_module(module_name)
        filename = _module_filename(module)
        if filename is None:
            return None
        with open(filename, "rb") as f:
            body = ast.parse(f.read()).body
        node, alias = next((stmt, a) for stmt in reversed(body) if isinstance(stmt, ast.ImportFrom)
                           for a in stmt.names if (a.asname or a.name) == name)
        origin = importlib.util.resolve_name("." * node.level + (node.module or ""),
                                             module.__package__)
        value = getattr(module, name)
        if (origin == module_name or isinstance(value, ModuleType)
                or getattr(importlib.import_module(origin), alias.name) is not value):
            return None
        return origin, alias.name
    except Exception:  # pylint: disable=broad-except
        # Not importable, no such import, or not what `name` holds at run time.
        return None


def _reexport_imports(node: ast.ImportFrom) -> dict[ast.alias, ast.stmt]:
    """Map each name `node` takes from a module that re-exports it to an import from its origin."""
    imports: dict[ast.alias, ast.stmt] = {}
    for alias in node.names:
        origin = (node.module, alias.name)
        seen = {origin}
        while (step := _reexport_origin(*origin)) and step not in seen:
            seen.add(step)
            origin = step
        module, name = origin
        if module != node.module:
            asname = alias.asname or (None if name == alias.name else alias.name)
            imports[alias] = ast.copy_location(
                ast.ImportFrom(
                    module=module,
                    names=[ast.copy_location(ast.alias(name=name, asname=asname), alias)],
                    level=0), node)
    return imports


class _SubmoduleImportSplitter(ast.NodeTransformer):
    """Rewrite `from pkg import mod` to `import pkg.mod as mod` for a submodule `mod`.

    The converter binds a module only through an `import` alias, so the
    `from` form leaves `mod` undefined (#8375). A name `pkg` re-exports is
    likewise imported from the module that defines it (#8962).
    """

    def visit_ImportFrom(  # pylint: disable=invalid-name,missing-function-docstring
            self, node: ast.ImportFrom) -> ast.stmt | list[ast.stmt]:
        if node.level or not node.module:
            return node
        submodules = [
            a for a in node.names if a.name != '*' and _is_submodule_import(node.module, a.name)
        ]
        imports: list[ast.stmt] = [
            ast.copy_location(
                ast.Import(names=[
                    ast.copy_location(
                        ast.alias(name=f"{node.module}.{a.name}", asname=a.asname or a.name), a)
                ]), node) for a in submodules
        ]
        reexports = _reexport_imports(node)
        node.names = [a for a in node.names if a not in submodules and a not in reexports]
        return ([node] if node.names else []) + list(reexports.values()) + imports


def split_submodule_imports(tree: ast.AST) -> None:
    """Bind each submodule named by a `from pkg import ...` through `import pkg.mod as mod`."""
    _SubmoduleImportSplitter().visit(tree)
    ast.fix_missing_locations(tree)


def resolve_module_file(module_qualname: str, output_dir: str) -> str | None:
    """Resolve a fully-qualified module name into an emit-able source file."""
    try:
        mod = import_module_by_name(module_qualname, output_dir)
    except SystemExit:
        return None
    filename = _module_filename(mod)
    if filename is None:
        return None
    return filename


def _extract_module_names(node: ast.Import | ast.ImportFrom) -> list[str]:
    names: list[str]
    if isinstance(node, ast.Import):
        names = [alias_node.name for alias_node in node.names]
    else:
        names = [node.module] if node.module else []

    filtered: list[str] = []
    for name in names:
        if not name:
            continue
        if _is_testing_framework(_base_module_name(name)):
            continue
        filtered.append(name)
    return filtered


def _find_cycle_from(graph: dict[str, set[str]], start: str) -> tuple[str, ...] | None:
    stack: list[str] = [start]
    in_stack: set[str] = {start}

    def dfs(current: str) -> tuple[str, ...] | None:
        for nxt in graph.get(current, set()):
            if nxt in in_stack:
                idx = stack.index(nxt)
                return tuple(stack[idx:] + [nxt])
            if nxt not in graph:
                continue
            stack.append(nxt)
            in_stack.add(nxt)
            found = dfs(nxt)
            if found:
                return found
            in_stack.remove(nxt)
            stack.pop()
        return None

    return dfs(start)


def _warn_if_cycle(import_graph: dict[str, set[str]], module_name: str) -> None:
    cycle = _find_cycle_from(import_graph, module_name)
    if not cycle or cycle in _reported_cycles:
        return
    _reported_cycles.add(cycle)
    readable = " -> ".join(cycle)
    _resolver_warning(f"{module_name} cyclic-import: {readable}")


def filter_imports(tree: ast.AST) -> ast.AST:
    """Remove unsupported testing-framework imports from module top level."""
    filtered_body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            filtered_names: list[ast.alias] = []
            for alias in node.names:
                base_module = _base_module_name(alias.name)
                if not _is_testing_framework(base_module):
                    filtered_names.append(alias)
            if filtered_names:
                node.names = filtered_names
                filtered_body.append(node)

        elif isinstance(node, ast.ImportFrom):
            if node.module:
                base_module = _base_module_name(node.module)
                if not _is_testing_framework(base_module):
                    filtered_body.append(node)
            else:
                filtered_body.append(node)
        else:
            filtered_body.append(node)

    tree.body = filtered_body
    return tree


# Preprocessors of every imported module, published so the entry module can
# adopt their signatures before its own body is finalized.
imported_signature_sources: list = []

# Per-module def-time default helpers that an importing module may reference.
default_helper_exports: dict = {}


def ensure_default_helper_imports(tree: ast.AST) -> None:
    """Import the def-time default helpers a filled call site now references.

    A container default is hoisted to a module-level variable where the
    function is defined; a call in another module reaches it only if the name
    is imported alongside the function itself.
    """
    referenced = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id.startswith("ESBMC_default_")
    }
    if not referenced:
        return

    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.module is None:
            continue
        owned = default_helper_exports.get(node.module)
        if not owned:
            continue
        already = {alias.name for alias in node.names}
        for helper in sorted(referenced & owned - already):
            node.names.append(ast.alias(name=helper, asname=None))
        ast.fix_missing_locations(node)


def process_collected_imports(output_dir: str,
                              callbacks: ResolverCallbacks,
                              entry_tree: ast.Module | None = None,
                              entry_preprocessor: object = None) -> None:
    """Emit collected imports after transitive discovery converges.

    Callback parameters wire parser-owned routines (parse, rewrite propagation,
    and AST emission) without coupling this module to parser internals.
    """
    parsed_trees: ParsedTreeState = {}
    visited: set[str] = set()
    import_graph: dict[str, set[str]] = {}

    while True:
        pending = sorted(set(module_imports.keys()) - visited)
        if not pending:
            break
        for module_name in pending:
            visited.add(module_name)
            filename = resolve_module_file(module_name, output_dir)
            if not filename:
                _warn_module_file_not_found(module_name)
                continue
            try:
                tree, preprocessor = callbacks.parse_file_canonicalised(filename)
            except (OSError, SyntaxError, UnicodeDecodeError) as exc:
                _resolver_warning(f"{module_name} module-parse-failed: {exc}")
                continue
            parsed_trees[module_name] = (tree, filename, preprocessor)
            module_exports[module_name] = callbacks.snapshot_exports(preprocessor)
            import_graph.setdefault(module_name, set())
            for subnode in ast.walk(tree):
                if isinstance(subnode, (ast.Import, ast.ImportFrom)):
                    callbacks.rewrite_relative_import(subnode, module_name)
                    for imported_name in _extract_module_names(subnode):
                        import_graph[module_name].add(imported_name)
                    process_imports(subnode, output_dir, subnode in tree.body)
            _warn_if_cycle(import_graph, module_name)

    callbacks.propagate_range_aliases(parsed_trees)

    if entry_tree is not None and entry_preprocessor is not None:
        _rename_builtin_defs(parsed_trees, entry_tree, entry_preprocessor)
        _hold_rebound_values(parsed_trees, entry_tree, entry_preprocessor)
    _finalize_parsed_trees(parsed_trees, entry_tree)

    # Each module was preprocessed in isolation, so it only knows its own call
    # signatures. Publish them, now that every body has been visited, for the
    # entry module to adopt before its own body is finalized: a call into an
    # imported module is otherwise converted without the arguments that
    # module's defaults would supply.
    imported_signature_sources.clear()
    imported_signature_sources.extend(
        (name, pp) for name, (_tree, _filename, pp) in parsed_trees.items())

    # A call site filled from those defaults references the def-time helper
    # holding the container default, so it has to be emitted alongside the
    # functions imported from its module. Kept out of `specific_names`, which
    # also drives submodule emission -- a helper is a plain module global.
    default_helper_exports.clear()
    for module_name, preprocessor in imported_signature_sources:
        if preprocessor.hoisted_default_names:
            default_helper_exports[module_name] = set(preprocessor.hoisted_default_names)

    _emit_collected_import_json(parsed_trees, output_dir, callbacks)


def _request_vararg_specializations(entry_tree: ast.Module, parsed_trees: ParsedTreeState) -> None:
    """Hand each imported module the arities the entry module calls its names with.

    A module builds the fixed-arity copies of a variadic def only for calls it
    sees, and it is finalized before the entry module.
    """
    sources = {}
    for node in ast.walk(entry_tree):
        if (isinstance(node, ast.ImportFrom) and node.module in parsed_trees
                and not is_imported_model(node.module)):
            preprocessor = parsed_trees[node.module][2]
            sources.update(
                (alias.name, preprocessor) for alias in node.names if alias.asname is None)
    for node in ast.walk(entry_tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in sources and not node.keywords
                and not any(isinstance(arg, ast.Starred) for arg in node.args)):
            arities = sources[node.func.id].external_vararg_arities
            arities.setdefault(node.func.id, set()).add(len(node.args))


def _imports_of(tree: ast.AST, module_name: str) -> tuple[set, set, set]:
    """The names `tree` binds the module to, the names it imports from the
    module, and those it imports in a way that hides their uses ("*" for a
    star import)."""
    module_names, from_names, hidden = set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            module_names.update(a.asname or a.name for a in node.names if a.name == module_name)
        elif isinstance(node, ast.ImportFrom) and node.module == module_name:
            for alias in node.names:
                if alias.name == "*" or alias.asname:
                    hidden.add(alias.name)
                else:
                    from_names.add(alias.name)
    return module_names, from_names, hidden


def _called_name(node: ast.AST, module_names: set, from_names: set) -> str | None:
    """The name of the module a call, or a bare reference, reaches."""
    if isinstance(node, ast.Name) and node.id in from_names:
        return node.id
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id in module_names):
        return node.attr
    return None


def _references_into(tree: ast.AST, module_name: str) -> tuple[dict, set]:
    """The calls `tree` makes to each name of `module_name`, and the names
    whose other uses it could not see: a name read other than to call it, an
    aliased or star import, or the module itself used as a value ("*")."""
    module_names, from_names, blocked = _imports_of(tree, module_name)
    refs: Counter = Counter()
    calls: dict = {}
    module_loads = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in module_names:
            module_loads += 1
        name = _called_name(node, module_names, from_names)
        if name is not None:
            refs[name] += 1
        if isinstance(node, ast.Call):
            callee = _called_name(node.func, module_names, from_names)
            if callee is not None:
                calls.setdefault(callee, []).append(node)
    attribute_loads = sum(_called_name(n, module_names, set()) is not None for n in ast.walk(tree))
    if module_loads != attribute_loads:
        blocked.add("*")
    blocked.update(name for name, count in refs.items() if count != len(calls.get(name, ())))
    return calls, blocked


def _request_type_specializations(entry_tree: ast.Module, parsed_trees: ParsedTreeState) -> None:
    """Hand each imported module the calls the entry module makes into it.

    A parameter that only ever receives builtin classes is read as those
    classes (#9049), which needs every call in view; the module is finalized
    before the entry module, so it is told here. Another module's reference
    to a name, or any use of it that cannot be seen, leaves that name alone.
    """
    if not parsed_trees:
        return
    entry_bound = next(iter(parsed_trees.values()))[2].names_bound_in(entry_tree)
    for module_name, parsed in parsed_trees.items():
        preprocessor = parsed[2]
        if "." in module_name or is_imported_model(module_name):
            continue
        preprocessor.external_bound_names = entry_bound
        calls, blocked = _references_into(entry_tree, module_name)
        preprocessor.external_type_calls = {
            name: nodes
            for name, nodes in calls.items() if name not in blocked
        }
        preprocessor.blocked_type_functions |= blocked
        for other_name, other in parsed_trees.items():
            if other_name != module_name:
                other_calls, other_blocked = _references_into(other[0], module_name)
                preprocessor.blocked_type_functions |= other_blocked | set(other_calls)


def _adopt_type_specializations(entry_tree: ast.Module, parsed_trees: ParsedTreeState) -> None:
    """Import the copies an imported module made in place of a def the entry
    module called, now that the calls name them."""
    for module_name, (_tree, _filename, preprocessor) in parsed_trees.items():
        specs = preprocessor.exported_type_specs
        if not specs:
            continue
        for node in ast.walk(entry_tree):
            if isinstance(node, ast.ImportFrom) and node.module == module_name:
                node.names = [
                    new for alias in node.names
                    for new in ([ast.alias(name=c, asname=None)
                                 for c in specs[alias.name]] if alias.name in specs else [alias])
                ]


def _follow_builtin_renames(pending: list, importers: dict, changed: set) -> None:
    """Have each importer follow each rename of `pending`, a module, a name it
    binds and the new name. A module that imports the name renames it in turn."""
    # pylint: disable-next=import-outside-toplevel
    from preprocessor.builtin_named_defs import follow_renamed_def
    for module_name, name, renamed in pending:
        if name in module_imports[module_name]['specific_names']:
            module_imports[module_name]['specific_names'] ^= {name, renamed}
        for importer, (tree, preprocessor) in importers.items():
            if importer != module_name and follow_renamed_def(tree, preprocessor.module_name,
                                                              module_name, name, renamed):
                changed.add(importer)
                if importer:
                    pending.append((importer, name, renamed))


def _bind_builtin_imports(importers: dict, modules: dict, changed: set) -> list:
    """Import under a name of its own each function that an importer imports
    from one of `modules` under the name of a builtin. Return the renames that
    the importers of a module follow."""
    # pylint: disable-next=import-outside-toplevel
    from preprocessor.builtin_named_defs import bind_builtin_imports
    pending = []
    for importer, (tree, preprocessor) in importers.items():
        suffix = "__esbmc_import_" + importer.replace(".", "_") if importer else "__esbmc_import"
        for scope, name, renamed in bind_builtin_imports(tree, preprocessor.module_name, modules,
                                                         suffix):
            changed.add(importer)
            if importer and scope is tree:
                pending.append((importer, name, renamed))
    return pending


def _rename_builtin_defs(parsed_trees: ParsedTreeState, entry_tree: ast.Module,
                         entry_preprocessor: object) -> None:
    """Rename each imported def named like a builtin, with what reads it, and
    each function imported under the name of a builtin."""
    # pylint: disable-next=import-outside-toplevel
    from preprocessor.builtin_named_defs import rename_builtin_defs
    modules = {
        name: (tree, preprocessor)
        for name, (tree, _filename, preprocessor) in parsed_trees.items()
        if not is_imported_model(_base_module_name(name))
    }
    pending = [
        (module_name, name, renamed) for module_name, (tree, pp) in modules.items()
        for name, renamed in rename_builtin_defs(tree, pp.module_name, "__esbmc_user_" +
                                                 module_name.replace(".", "_")).items()
    ]
    changed = {module_name for module_name, _name, _renamed in pending}
    # The last importer is the program, which no module imports.
    importers = {**modules, "": (entry_tree, entry_preprocessor)}
    _follow_builtin_renames(pending, importers, changed)
    _follow_builtin_renames(_bind_builtin_imports(importers, modules, changed), importers, changed)
    for importer in changed:
        importers[importer][1].rescan_renamed(importers[importer][0])


def _hold_rebound_values(parsed_trees: ParsedTreeState, entry_tree: ast.Module,
                         entry_preprocessor: object) -> None:
    """Keep each value a `from` import binds apart from a later rebinding in its module."""
    # pylint: disable-next=import-outside-toplevel
    from preprocessor.rebound_imports import hold_rebound_values
    modules = {
        name: tree
        for name, (tree, _filename, _pp) in parsed_trees.items()
        if not is_imported_model(_base_module_name(name))
    }
    preprocessors = [parsed_trees[name][2] for name in modules] + [entry_preprocessor]
    trees = [*modules.values(), entry_tree]
    held = hold_rebound_values(modules, trees)
    for tree, preprocessor, holds in zip(trees, preprocessors, held):
        if holds:
            preprocessor.rescan_renamed(tree)


def _unalias_imported_classes(entry_tree: ast.Module, parsed_trees: ParsedTreeState) -> None:
    """Read `from m import Cls as A` as `from m import Cls`, with each `A` read
    as `Cls`, when `m` defines the class `Cls` and `A` and `Cls` name nothing
    else: the converter finds an imported class by its own name only."""
    bound = Counter(name for node in ast.walk(entry_tree) for name in _bound_names(node))
    names = [node for node in ast.walk(entry_tree) if isinstance(node, ast.Name)]
    taken = set(bound) | {node.id for node in names}
    renamed = {}
    for stmt in entry_tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module in parsed_trees:
            classes = {
                node.name
                for node in parsed_trees[stmt.module][0].body if isinstance(node, ast.ClassDef)
            }
            for alias in stmt.names:
                if bound[alias.asname] == 1 and alias.name in classes - taken:
                    renamed[alias.asname] = alias.name
                    alias.asname = None
    for node in names:
        node.id = renamed.get(node.id, node.id)


def _finalize_parsed_trees(parsed_trees: ParsedTreeState, entry_tree: ast.Module | None) -> None:
    if entry_tree is not None:
        _unalias_imported_classes(entry_tree, parsed_trees)
    _qualify_imported_nested_classes(parsed_trees, entry_tree)
    if entry_tree is not None:
        _request_vararg_specializations(entry_tree, parsed_trees)
        _request_type_specializations(entry_tree, parsed_trees)
        _mark_unmodelled_classes(entry_tree)
    for tree, _filename, _pp in parsed_trees.values():
        _mark_unmodelled_classes(tree)
    started: set[str] = set()
    done: set[str] = set()
    for module_name in parsed_trees:
        _finalize_after_imports(module_name, parsed_trees, started, done)
    for module_name, (_tree, _filename, preprocessor) in parsed_trees.items():
        module_imports[module_name]['specific_names'].update(
            preprocessor.exported_vararg_specs.values())
    if entry_tree is not None:
        _adopt_type_specializations(entry_tree, parsed_trees)
        _separate_colliding_classes(entry_tree, parsed_trees)


def _finalize_after_imports(module_name: str, parsed_trees: ParsedTreeState, started: set[str],
                            done: set[str]) -> None:
    """Finalize a module after the modules it imports names from.

    It then adopts their signatures, as the entry module does, so a call it
    makes into them is bound too: defaults filled, extra arguments a TypeError.
    A module in an import cycle adopts only from those already finalized.
    """
    if module_name in started:
        return
    started.add(module_name)
    tree, _filename, preprocessor = parsed_trees[module_name]
    imports = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module in parsed_trees
    ]
    for node in imports:
        _finalize_after_imports(node.module, parsed_trees, started, done)
    # The operational models are written against the converter, not checked
    # against one another's signatures.
    if not is_imported_model(module_name):
        for node in (node for node in imports if node.module in done):
            preprocessor.adopt_module_signatures(parsed_trees[node.module][2],
                                                 {alias.name
                                                  for alias in node.names},
                                                 not is_imported_model(node.module))
    preprocessor.finalize_module(tree)
    done.add(module_name)


def _qualify_imported_nested_classes(parsed_trees: ParsedTreeState,
                                     entry_tree: ast.Module | None) -> None:
    hoisted = {
        name: pp.hoisted_classes
        for name, (_tree, _filename, pp) in parsed_trees.items() if not is_imported_model(name)
    }
    importers = [(None, entry_tree)] if entry_tree is not None else []
    importers += [(name, tree) for name, (tree, _filename, _pp) in parsed_trees.items()
                  if not is_imported_model(name)]
    for module_name, names in qualify_imported_nested_classes(hoisted, importers).items():
        module_imports[module_name]['specific_names'].update(names)


def _separate_colliding_classes(entry_tree: ast.Module, parsed_trees: ParsedTreeState) -> None:
    trees = {name: tree for name, (tree, _filename, _pp) in parsed_trees.items()}
    models = [name for name in trees if is_imported_model(name)]
    for module_name, renames in separate_colliding_classes(entry_tree, trees, models).items():
        names = module_imports[module_name]['specific_names']
        for old, new in renames.items():
            if old in names:
                names.discard(old)
                names.add(new)


def _emit_collected_import_json(
    parsed_trees: ParsedTreeState,
    output_dir: str,
    callbacks: ResolverCallbacks,
) -> None:
    for module_name, import_info in module_imports.items():
        imported_elements = None if import_info['import_all'] else [
            ast.alias(name, None) for name in (import_info['specific_names']
                                               | default_helper_exports.get(module_name, set()))
        ]

        for name in sorted(import_info['specific_names']):
            emit_module_json(
                f"{module_name}.{name}",
                output_dir,
                callbacks.generate_ast_json,
                callbacks.parse_file_canonicalised,
            )

        if module_name not in parsed_trees:
            continue

        tree, filename, _preprocessor = parsed_trees[module_name]
        callbacks.generate_ast_json(
            tree,
            filename,
            imported_elements,
            output_dir,
            module_qualname=module_name,
        )


def rewrite_relative_import(node: ast.ImportFrom, parent_module: str | None) -> None:
    """Rewrite relative imports to absolute module names for resolver passes."""
    lvl = getattr(node, "level", 0)
    if lvl <= 0 or not parent_module:
        return

    parts = parent_module.split(".")
    if lvl > len(parts):
        _resolver_warning(
            f"{parent_module} relative-import-level-too-high: level={lvl}, "
            f"target={node.module or '<package>'}", )
    idx = len(parts) - lvl
    base = parent_module if idx <= 0 else ".".join(parts[:idx])
    node.module = f"{base}.{node.module}" if node.module else base
    node.level = 0


def _emit_submodule_asts(
    module_dir: str,
    base_module: str,
    output_dir: str,
    generate_ast_json_fn: GenerateAstJsonFn,
) -> None:
    for root, dirs, files in os.walk(module_dir):
        # Keep traversal deterministic across platforms/runs for stable CI output.
        dirs.sort()
        for file in sorted(files):
            if not file.endswith('.py'):
                continue
            full_path = os.path.join(root, file)
            try:
                with open(full_path, "rb") as f:
                    tree = ast.parse(f.read())
            except (OSError, UnicodeDecodeError, SyntaxError) as exc:
                _resolver_warning(
                    f"{base_module}.{file} submodule-parse-failed: {full_path}: {exc}", )
                continue
            generate_ast_json_fn(tree, full_path, None, f"{output_dir}/{base_module}")


def detect_and_process_submodules(
    node: ast.AST,
    processed_submodules: set[str],
    output_dir: str,
    generate_ast_json_fn: GenerateAstJsonFn,
) -> None:
    """Emit AST JSON for discovered modeled submodules referenced via attributes."""
    if not isinstance(node, ast.Attribute):
        return

    value = node.value
    if not isinstance(value, ast.Name):
        return

    base_module = import_aliases.get(value.id)
    if not base_module or not _is_imported_model(base_module):
        return

    full_module = f"{base_module}.{node.attr}"
    if full_module in processed_submodules:
        return

    processed_submodules.add(full_module)
    try:
        module = import_module_by_name(full_module, output_dir)
    except SystemExit:
        return

    file_path = _module_filename(module)
    if not file_path:
        return

    _emit_submodule_asts(
        os.path.dirname(file_path),
        base_module,
        output_dir,
        generate_ast_json_fn,
    )


def emit_module_json(
    module_qualname: str,
    output_dir: str,
    generate_ast_json_fn: GenerateAstJsonFn,
    parse_file_canonicalised_fn: ParseFileCanonicalisedFn,
) -> None:
    """Parse and emit JSON for one module resolved by qualified name."""
    filename = resolve_module_file(module_qualname, output_dir)
    if not filename:
        _warn_module_file_not_found(module_qualname)
        return
    try:
        tree, _preprocessor = parse_file_canonicalised_fn(filename)
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        _resolver_warning(f"{module_qualname} module-parse-failed: {exc}")
        return
    generate_ast_json_fn(tree, filename, None, output_dir, module_qualname=module_qualname)
