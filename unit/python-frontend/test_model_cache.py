"""The canonicalised operational models the build stores (parser/model_cache.py).

A model's canonical form depends only on its source and on the parser's own
code, so the build computes it once and every run reuses it. These tests
build the cache in a copy of the bundled tree, as ESBMC materialises it, and
run the real parser in a separate interpreter: a hit must give the parse it
replaces, and anything the key covers that differs must fall back to parsing.
"""
import json
import pathlib
import pickle
import shutil
import subprocess
import sys

import pytest

FRONTEND = pathlib.Path(__file__).resolve().parents[2] / "src" / "python-frontend"

# Parses a model through the cache and reports whether the parser ran and
# whether the result equals a fresh parse.
PROBE = """
import ast, json, sys
root, model = sys.argv[1], sys.argv[2]
sys.path[:0] = [root, root + "/parser"]
import range_alias_pipeline, model_cache
calls = []
def parse(filename):
    calls.append(filename)
    return range_alias_pipeline.parse_file_canonicalised(filename)
tree, preprocessor = model_cache.cached(parse, root)(model)
fresh_tree, fresh = range_alias_pipeline.parse_file_canonicalised(model)
# CPython's parser shares one node per context and operator between every
# tree; the preprocessor makes others. A node is a shared one iff the parse's
# is.
kinds = (ast.expr_context, ast.boolop, ast.operator, ast.unaryop, ast.cmpop)
shared = {type(n): n for n in ast.walk(ast.parse(
    "x = a + b - c * d @ e / f % g ** h << i >> j | k ^ l & m // n\\n"
    "y = not a and b or c\\nz = ~a, +a, -a\\n"
    "u = a == b != c < d <= e > f >= g is h is not i in j not in k\\ndel x\\n"))
    if isinstance(n, kinds)}
def is_shared(node):
    return isinstance(node, kinds) and shared.get(type(node)) is node
same_sharing = all(is_shared(a) == is_shared(b)
                   for a, b in zip(ast.walk(tree), ast.walk(fresh_tree)))
print(json.dumps({
    "parsed": len(calls),
    "same_tree": ast.dump(tree, include_attributes=True)
                 == ast.dump(fresh_tree, include_attributes=True),
    "shared_contexts": same_sharing,
    "module_name": preprocessor.module_name,
    "same_state": sorted(vars(preprocessor)) == sorted(vars(fresh)),
}))
"""


def bundle(root: pathlib.Path) -> pathlib.Path:
    """The Python files of the frontend, laid out as the build bundles them."""
    shutil.copytree(
        FRONTEND,
        root,
        ignore=lambda d, names: [
            n for n in names
            if not (pathlib.Path(d, n).is_dir() or n.endswith(".py")) or n == "__pycache__"
        ])
    return root


def build_cache(root: pathlib.Path) -> None:
    subprocess.run([
        sys.executable, "-B",
        str(root / "parser" / "model_cache.py"),
        str(root),
        str(root / "model_cache.pickle")
    ],
                   check=True)


def probe(root: pathlib.Path, model: str) -> dict:
    out = subprocess.run(
        [sys.executable, "-B", "-c", PROBE,
         str(root), str(root / "models" / model)],
        check=True,
        capture_output=True,
        text=True).stdout
    return json.loads(out.splitlines()[-1])


@pytest.fixture(scope="module")
def cached_root(tmp_path_factory):
    """A run's tree holding a cache built elsewhere, as the build's is."""
    base = tmp_path_factory.mktemp("cache")
    built = bundle(base / "build")
    build_cache(built)
    root = bundle(base / "run")
    shutil.copy(built / "model_cache.pickle", root)
    return root


def test_hit_replaces_the_parse(cached_root):
    result = probe(cached_root, "numpy.py")
    assert result["parsed"] == 0
    assert result["same_tree"] and result["same_state"]
    assert result["shared_contexts"]
    assert result["module_name"] == str(cached_root / "models" / "numpy.py")


def test_changed_model_is_parsed(tmp_path):
    root = bundle(tmp_path / "frontend")
    build_cache(root)
    with open(root / "models" / "math.py", "a", encoding="utf-8") as f:
        f.write("\n\ndef added_after_the_build() -> int:\n    return 1\n")
    result = probe(root, "math.py")
    assert result["parsed"] == 1 and result["same_tree"]


def test_changed_parser_code_is_parsed(tmp_path):
    root = bundle(tmp_path / "frontend")
    build_cache(root)
    with open(root / "preprocessor" / "__init__.py", "a", encoding="utf-8") as f:
        f.write("\n# edited after the build\n")
    assert probe(root, "math.py")["parsed"] == 1


def test_unreadable_cache_is_parsed(tmp_path):
    root = bundle(tmp_path / "frontend")
    (root / "model_cache.pickle").write_bytes(b"not a pickle")
    assert probe(root, "math.py")["parsed"] == 1


@pytest.mark.parametrize("damage", ["payload", "shape"])
def test_damaged_entry_is_parsed(tmp_path, damage):
    root = bundle(tmp_path / "frontend")
    build_cache(root)
    path = root / "model_cache.pickle"
    with open(path, "rb") as f:
        data = pickle.load(f)
    digest, payload = data["entries"]["math.py"]
    data["entries"]["math.py"] = ((digest, payload[:len(payload) // 2])
                                  if damage == "payload" else 42)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    result = probe(root, "math.py")
    assert result["parsed"] == 1 and result["same_tree"]


def test_key_covers_the_interpreter(cached_root):
    out = subprocess.run([
        sys.executable, "-B", "-c", "import sys; sys.path[:0] = [sys.argv[1] + '/parser']; "
        "import model_cache as m; print(m.code_digest(sys.argv[1]) != "
        "m.code_digest(sys.argv[1], version='another interpreter'))",
        str(cached_root)
    ],
                         check=True,
                         capture_output=True,
                         text=True).stdout
    assert out.strip() == "True"


@pytest.mark.parametrize(
    "program",
    [
        "import numpy as np\n\na = np.array([1.0, 2.0])\nassert np.sum(a) == 3.0\n",
        "from numpy import zeros\nimport math\n\nassert len(zeros(2)) == 2\n"
        "assert math.sqrt(4.0) == 2.0\n",
        # A pass that sets a position on a shared Load node shows it in every
        # module's JSON (regression/python/getitem_array_attribute).
        "from array import array\n\n\nclass Grid:\n    def __init__(self):\n"
        "        self.data = array(\"d\", [0.0, 0.0, 0.0, 0.0])\n\n\n"
        "assert Grid().data[3] == 0.0\n",
        # The same for a comparison operator
        # (regression/python/github_6745_unittest_main).
        "import unittest\n\n\nclass T(unittest.TestCase):\n\n"
        "    def setUp(self) -> None:\n        self.base = 2\n\n"
        "    def test_compare(self) -> None:\n"
        "        self.assertTrue(self.base > 1)\n\n\nunittest.main()\n",
    ])
def test_parser_output_is_unchanged(tmp_path, program):
    """The JSON the parser writes for ESBMC is the same with the cache."""
    outputs = []
    for name, cached in (("plain", False), ("cached", True)):
        root = bundle(tmp_path / name)
        if cached:
            build_cache(root)
        source = tmp_path / (name + "_main.py")
        source.write_text(program, encoding="utf-8")
        subprocess.run(
            [sys.executable, "-B",
             str(root / "parser" / "__main__.py"),
             str(source),
             str(root)],
            check=True,
            capture_output=True)
        outputs.append({
            p.name:
            p.read_text(encoding="utf-8").replace(str(root), "@").replace(str(source), "@main")
            for p in root.glob("*.json") if not p.name.endswith("_main.json")
        })
    assert outputs[0] and outputs[0].keys() == outputs[1].keys()
    assert outputs[0] == outputs[1]
