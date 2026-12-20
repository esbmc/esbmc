"""Canonicalised operational models, computed once when ESBMC is built.

`parse_file_canonicalised` of a model in models/ depends only on the model's
source and on the parser's own code, yet it is most of what parsing a program
that imports numpy or math costs (1.4 s of the 2.2 s parse of a trivial
NumPy program). The build therefore runs it for every model and stores the
result next to the bundled sources; a run that parses a model takes the stored
tree and preprocessor instead, provided the interpreter, the parser's code and
the model are those it was built from. Anything else is parsed as before.

The cache is bundled into the ESBMC binary and materialised with the parser,
never read from a shared writable location: unpickling runs code.

  python3 -B parser/model_cache.py <python-frontend dir> <output file>
"""

from __future__ import annotations

import ast
import hashlib
import io
import os
import pickle
import sys
from typing import Any, Callable

CACHE_NAME = "model_cache.pickle"
MODELS = "models"

ParseFn = Callable[[str], Any]


def _sources(root: str, include_models: bool):
    """The bundled Python files under `root`, relative and sorted."""
    for directory, subdirs, files in os.walk(root):
        relative = os.path.relpath(directory, root)
        subdirs[:] = sorted(
            d for d in subdirs
            if d != "__pycache__" and (include_models or relative != "." or d != MODELS))
        for name in sorted(files):
            if name.endswith(".py"):
                yield os.path.normpath(os.path.join(relative, name))


# CPython's parser gives every tree the same node for each context (Load,
# Store, Del) and operator (Add, Not, And, Gt, ...), so an attribute a pass
# sets on one shows wherever it appears. A tree from the cache keeps pointing
# at this process's, and only where the parse did: the preprocessor also
# builds nodes of its own.
_SHARED_SOURCE = ("x = a + b - c * d @ e / f % g ** h << i >> j | k ^ l & m // n\n"
                  "y = not a and b or c\n"
                  "z = ~a, +a, -a\n"
                  "u = a == b != c < d <= e > f >= g is h is not i in j not in k\n"
                  "del x\n")
_SHARED = {
    type(node).__name__: node
    for node in ast.walk(ast.parse(_SHARED_SOURCE))
    if isinstance(node, (ast.expr_context, ast.boolop, ast.operator, ast.unaryop, ast.cmpop))
}


class _Pickler(pickle.Pickler):

    def persistent_id(self, obj):  # pylint: disable=arguments-renamed
        name = type(obj).__name__
        return name if name in _SHARED and _SHARED[name] is obj else None


class _Unpickler(pickle.Unpickler):

    def persistent_load(self, pid):  # pylint: disable=arguments-renamed
        return _SHARED[pid]


def _dumps(value) -> bytes:
    out = io.BytesIO()
    _Pickler(out, pickle.HIGHEST_PROTOCOL).dump(value)
    return out.getvalue()


def _digest(path: str) -> str:
    with open(path, "rb") as source:
        return hashlib.sha256(source.read()).hexdigest()


def code_digest(root: str, version: str = sys.version) -> str:
    """What a model's canonical form depends on besides the model: the
    interpreter and every bundled source outside models/."""
    digest = hashlib.sha256(version.encode())
    for relative in _sources(root, include_models=False):
        digest.update(relative.encode() + b"\0" + _digest(os.path.join(root, relative)).encode())
    return digest.hexdigest()


def build(root: str, output: str, parse: ParseFn) -> None:
    """Store `parse` of every model under `root`/models in `output`."""
    models = os.path.join(root, MODELS)
    entries = {}
    for relative in _sources(models, include_models=True):
        path = os.path.join(models, relative)
        try:
            entries[relative] = (_digest(path), _dumps(parse(path)))
        except Exception as error:  # pylint: disable=broad-exception-caught
            # The cache is optional: a model this interpreter cannot
            # canonicalise is parsed at run time, where its error surfaces.
            print(f"model_cache: {relative} not cached: {error}", file=sys.stderr)
    with open(output, "wb") as out:
        pickle.dump({"code": code_digest(root), "entries": entries}, out, pickle.HIGHEST_PROTOCOL)


def _load_entry(entry, filename: str):
    """`entry`'s tree and preprocessor for `filename`, or None to parse it."""
    try:
        digest, payload = entry
        if digest != _digest(filename):
            return None
        tree, preprocessor = _Unpickler(io.BytesIO(payload)).load()
        preprocessor.module_name = filename
        return tree, preprocessor
    except Exception:  # pylint: disable=broad-exception-caught
        # Absent, malformed or damaged: parse as before.
        return None


def cached(parse: ParseFn, root: str) -> ParseFn:
    """`parse`, answered from `root`'s cache for a model the key still fits."""
    models = os.path.join(os.path.abspath(root), MODELS)
    entries = None

    def load():
        try:
            with open(os.path.join(root, CACHE_NAME), "rb") as stored:
                data = pickle.load(stored)
            return data["entries"] if data["code"] == code_digest(root) else {}
        except Exception:  # pylint: disable=broad-exception-caught
            # Absent, truncated or from another build: parse as before.
            return {}

    def parse_cached(filename: str):
        nonlocal entries
        try:
            relative = os.path.relpath(os.path.abspath(filename), models)
        except ValueError:  # another drive, on Windows
            return parse(filename)
        if relative.startswith(os.pardir):
            return parse(filename)
        if entries is None:
            entries = load()
        loaded = _load_entry(entries.get(os.path.normpath(relative)), filename)
        return parse(filename) if loaded is None else loaded

    return parse_cached


def _main(argv: list[str]) -> None:
    root, output = argv
    sys.path[:0] = [root, os.path.join(root, "parser")]
    # pylint: disable-next=import-outside-toplevel
    from range_alias_pipeline import parse_file_canonicalised
    build(root, output, parse_file_canonicalised)


if __name__ == "__main__":
    _main(sys.argv[1:])
