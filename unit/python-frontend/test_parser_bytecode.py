"""The parser's bytecode the build bundles with ESBMC (scripts/parser_bytecode.py).

A run must import the parser from the bytecode, and behave as it does from the
sources when the bytecode does not apply. What was loaded is read from the
interpreter's own -v report, not from timing.
"""

import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "src" / "python-frontend"
SCRIPT = ROOT / "scripts" / "parser_bytecode.py"
PROGRAM = "def f(x: int) -> int:\n    return x + 1\n\n\nassert f(1) == 2\n"


def modules():
    """The modules the build compiles (src/python-frontend/CMakeLists.txt)."""
    return sorted(
        str(p.relative_to(FRONTEND)) for p in FRONTEND.rglob("*.py")
        if p.relative_to(FRONTEND).parts[0] not in ("models", "stubs") and p.name != "__main__.py")


def compile_bytecode(root: pathlib.Path, output: pathlib.Path, names, env=None):
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT),
         str(root), str(output), *names],
        check=True,
        capture_output=True,
        text=True,
        env=env)


def sources(root: pathlib.Path) -> pathlib.Path:
    """The Python files of the frontend, as a run materialises them."""
    shutil.copytree(FRONTEND, root, ignore=shutil.ignore_patterns("__pycache__"))
    return root


@pytest.fixture(scope="module", name="bytecode")
def built_bytecode(tmp_path_factory):
    output = tmp_path_factory.mktemp("bytecode")
    compile_bytecode(FRONTEND, output, modules())
    return output


@pytest.fixture(name="tree")
def run_tree(tmp_path, bytecode):
    """A run's tree: the sources with the bytecode built elsewhere."""
    root = sources(tmp_path / "run")
    shutil.copytree(bytecode, root, dirs_exist_ok=True)
    return root


def parse(root: pathlib.Path, options=(), env=None, program=PROGRAM):
    """Run the parser; its result, its JSON and where its modules came from."""
    work = root.parent / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    (work / "program.py").write_text(program, encoding="utf-8")
    run = subprocess.run([
        sys.executable, "-v", *options,
        str(root / "parser" / "__main__.py"),
        str(work / "program.py"),
        str(work)
    ],
                         check=False,
                         capture_output=True,
                         text=True,
                         env={
                             **os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                             **(env or {})
                         })
    here = re.escape(str(root))
    cached = set(re.findall(rf"code object from '{here}/(.*\.pyc)'", run.stderr))
    compiled = set(re.findall(rf"code object from '?({here}/[^'\n]*\.py)'?$", run.stderr, re.M))
    emitted = work / "program.json"
    tree = json.loads(emitted.read_text(encoding="utf-8")) if emitted.exists() else None
    return run, tree, cached, compiled


posix_paths = pytest.mark.skipif(os.name == "nt", reason="reads POSIX paths from the -v report")


@posix_paths
def test_every_import_reads_the_bytecode(tree):
    run, _, cached, compiled = parse(tree)
    assert run.returncode == 0
    assert len(cached) > 50
    assert not compiled


@posix_paths
def test_without_the_bytecode_imports_compile(tmp_path):
    run, _, cached, compiled = parse(sources(tmp_path / "run"))
    assert run.returncode == 0
    assert not cached
    assert len(compiled) > 50


@pytest.mark.parametrize("program", [
    PROGRAM,
    "import math\n\nassert math.gcd(6, 9) == 3\n",
    "class A:\n    def m(self) -> int:\n        return 1\n\n\nassert A().m() == 1\n",
    "def broken(:\n",
])
def test_result_is_unchanged(tree, tmp_path, program):
    plain = sources(tmp_path / "plain")
    with_bytecode, tree_bytecode, _, _ = parse(tree, program=program)
    without, tree_plain, _, _ = parse(plain, program=program)
    assert with_bytecode.returncode == without.returncode
    assert tree_bytecode == tree_plain

    def output(run, root):
        return run.stdout.replace(str(root), "<root>")

    assert output(with_bytecode, tree) == output(without, plain)


@posix_paths
def test_changed_source_is_compiled(tree):
    path = tree / "parser" / "rewrite_re.py"
    path.write_text(path.read_text(encoding="utf-8") + "\nprint('edited source ran')\n",
                    encoding="utf-8")
    run, _, _, compiled = parse(tree)
    assert "edited source ran" in run.stdout
    assert str(path) in compiled


@posix_paths
@pytest.mark.parametrize("damage", ["absent", "empty", "truncated", "magic"])
def test_unusable_bytecode_is_compiled(tree, damage):
    path = next((tree / "parser" / "__pycache__").glob("rewrite_re.*.pyc"))
    data = path.read_bytes()
    if damage == "absent":
        path.unlink()
    elif damage == "empty":
        path.write_bytes(b"")
    elif damage == "truncated":
        path.write_bytes(data[:10])
    else:
        path.write_bytes(b"\0\0\r\n" + data[4:])
    run, emitted, _, compiled = parse(tree)
    assert run.returncode == 0 and emitted is not None
    assert str(tree / "parser" / "rewrite_re.py") in compiled


def test_corrupt_payload_is_no_result(tree):
    path = next((tree / "parser" / "__pycache__").glob("rewrite_re.*.pyc"))
    path.write_bytes(path.read_bytes()[:16] + b"\xff\xff\xff\xff")
    run, emitted, _, _ = parse(tree)
    assert run.returncode != 0
    assert emitted is None


@posix_paths
@pytest.mark.parametrize("options, env", [(("-O", ), {}), ((), {"PYTHONPYCACHEPREFIX": "prefix"})])
def test_other_cache_names_compile(tree, tmp_path, options, env):
    env = {name: str(tmp_path / value) for name, value in env.items()}
    run, emitted, cached, _ = parse(tree, options=options, env=env)
    assert run.returncode == 0 and emitted is not None
    assert not cached


def test_uncompilable_module_leaves_no_usable_bytecode(tmp_path):
    root = tmp_path / "root"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    (root / "pkg" / "good.py").write_text("x = 1\n", encoding="utf-8")
    run = compile_bytecode(root, tmp_path / "out", ["pkg/bad.py", "pkg/good.py"])
    assert "pkg/bad.py not compiled" in run.stderr
    cache = tmp_path / "out" / "pkg" / "__pycache__"
    assert next(cache.glob("bad.*.pyc")).read_bytes() == b""
    assert next(cache.glob("good.*.pyc")).read_bytes()


@pytest.mark.parametrize("variable, value", [("PYTHONOPTIMIZE", "2"),
                                             ("PYTHONPYCACHEPREFIX", "elsewhere")])
def test_build_environment_does_not_move_the_output(tmp_path, variable, value):
    env = {**os.environ, variable: str(tmp_path / value) if value == "elsewhere" else value}
    compile_bytecode(FRONTEND, tmp_path / "out", ["parser/bootstrap.py"], env=env)
    tag = sys.implementation.cache_tag
    assert (tmp_path / "out" / "parser" / "__pycache__" / f"bootstrap.{tag}.pyc").stat().st_size
    assert not (tmp_path / "elsewhere").exists()


# What the built binary bundles. CMake names it; run without it, as from a
# source tree, these are skipped.
ESBMC = os.environ.get("ESBMC_BINARY", "")
needs_binary = pytest.mark.skipif(not os.path.exists(ESBMC) or os.name == "nt",
                                  reason="needs the built esbmc and a POSIX shell")


@pytest.fixture(scope="module", name="bundled")
def bundled_tree(tmp_path_factory):
    """The tree the binary materialises, copied before the parser runs."""
    base = tmp_path_factory.mktemp("bundled")
    wrapper = base / "python3"
    wrapper.write_text(
        "#!/bin/sh\n"
        f"cp -r \"$(dirname \"$(dirname \"$1\")\")\" '{base}/tree'\n"
        f"exec '{sys.executable}' \"$@\"\n",
        encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    (base / "program.py").write_text(PROGRAM, encoding="utf-8")
    subprocess.run(
        [ESBMC, str(base / "program.py"), "--python",
         str(wrapper), "--parse-tree-only"],
        check=True,
        capture_output=True)
    return base / "tree"


@needs_binary
def test_the_binary_imports_its_bytecode(bundled):
    run, _, cached, compiled = parse(bundled)
    assert run.returncode == 0
    assert len(cached) > 50
    assert not compiled


@needs_binary
def test_the_binary_reads_its_model_cache(bundled):
    probe = ("import sys\n"
             "root = sys.argv[1]\n"
             "sys.path[:0] = [root, root + '/parser']\n"
             "import model_cache\n"
             "def parse(filename):\n"
             "    raise SystemExit('parsed ' + filename)\n"
             "model_cache.cached(parse, root)(root + '/models/math.py')\n")
    subprocess.run([sys.executable, "-B", "-c", probe, str(bundled)], check=True)
