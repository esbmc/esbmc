"""Differential tests validating the pure-Python subset of the math model against CPython.

models/math.py mostly delegates to ESBMC intrinsics (``__ESBMC_*``) with no Python
binding — the transcendentals (sin, cos, exp, log, sqrt, ...) return None under
CPython and are out of scope here. This module tests only the functions whose body
is pure Python: the integer/combinatoric helpers plus floor/ceil/trunc, degrees/
radians, isclose, frexp, ulp and nextafter.

These use the exact intrinsics isinf, isnan, fabs, copysign and ldexp, which are bound
to their CPython equivalents. No transcendental intrinsic is bound, so this stays a
test of the pure-Python logic only.
"""

import importlib.util
import math
import os
import re

from hypothesis import assume, given, settings, strategies as st


def load_math_model():
    """Load models/math.py, binding its exact intrinsics to CPython math."""
    model_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..", "..", "src", "python-frontend", "models", "math.py"
        )
    )
    with open(model_path, encoding="utf-8") as f:
        source = f.read()
    # The model declares some intrinsics as stubs, which would replace the bindings.
    source = re.sub(r"def __ESBMC_\w+\(.*\) -> \w+:\n    \.\.\.\n", "", source)
    spec = importlib.util.spec_from_file_location("math_model", model_path)
    mod = importlib.util.module_from_spec(spec)
    for name in ("isinf", "isnan", "fabs", "copysign", "ldexp"):
        setattr(mod, "__ESBMC_" + name, getattr(math, name))
    exec(compile(source, model_path, "exec"), mod.__dict__)  # pylint: disable=exec-used
    return mod


_m = load_math_model()


small_ints = st.integers(min_value=-10000, max_value=10000)
nonneg_small = st.integers(min_value=0, max_value=200)
finite_floats = st.floats(allow_nan=False, allow_infinity=False,
                          min_value=-1e15, max_value=1e15)


powers_of_two = st.builds(math.ldexp, st.sampled_from([1.0, -1.0]), st.integers(-1074, 1023))
all_floats = st.one_of(st.floats(), powers_of_two)


def same_float(a, b):
    """Bit equality, except that all NaNs are equal."""
    return repr(a) == repr(b)


class TestIntegerHelpers:
    @given(a=small_ints, b=small_ints)
    @settings(max_examples=300)
    def test_gcd(self, a, b):
        assert _m.gcd(a, b) == math.gcd(a, b)

    @given(a=small_ints, b=small_ints)
    @settings(max_examples=300)
    def test_lcm(self, a, b):
        assert _m.lcm(a, b) == math.lcm(a, b)

    @given(n=nonneg_small)
    @settings(max_examples=200)
    def test_factorial(self, n):
        assert _m.factorial(n) == math.factorial(n)

    @given(n=nonneg_small, k=nonneg_small)
    @settings(max_examples=300)
    def test_comb(self, n, k):
        assert _m.comb(n, k) == math.comb(n, k)

    @given(n=nonneg_small, k=nonneg_small)
    @settings(max_examples=300)
    def test_perm_with_k(self, n, k):
        assert _m.perm(n, k) == math.perm(n, k)

    @given(n=nonneg_small)
    @settings(max_examples=200)
    def test_perm_default_k(self, n):
        # model perm(n) with default k == -1 returns factorial(n); math.perm(n) too.
        assert _m.perm(n) == math.perm(n)

    @given(n=st.integers(min_value=0, max_value=10**12))
    @settings(max_examples=300)
    def test_isqrt(self, n):
        assert _m.isqrt(n) == math.isqrt(n)

    @given(values=st.lists(st.integers(min_value=-50, max_value=50), max_size=12),
           start=st.integers(min_value=-10, max_value=10))
    @settings(max_examples=300)
    def test_prod(self, values, start):
        assert _m.prod(values, start) == math.prod(values, start=start)


class TestRoundingHelpers:
    @given(x=finite_floats)
    @settings(max_examples=400)
    def test_floor(self, x):
        assert _m.floor(x) == math.floor(x)

    @given(x=finite_floats)
    @settings(max_examples=400)
    def test_ceil(self, x):
        assert _m.ceil(x) == math.ceil(x)

    @given(x=finite_floats)
    @settings(max_examples=400)
    def test_trunc(self, x):
        assert _m.trunc(x) == math.trunc(x)


class TestFloatHelpers:
    @given(x=finite_floats)
    @settings(max_examples=300)
    def test_degrees(self, x):
        # Same formula and same pi as CPython -> bit-identical.
        assert _m.degrees(x) == math.degrees(x)

    @given(x=finite_floats)
    @settings(max_examples=300)
    def test_radians(self, x):
        assert _m.radians(x) == math.radians(x)

    @given(a=all_floats, b=all_floats)
    @settings(max_examples=400)
    def test_isclose_default_tolerances(self, a, b):
        assert _m.isclose(a, b) == math.isclose(a, b)

    @given(a=all_floats, b=all_floats,
           rel=st.floats(min_value=0.0, max_value=1.0),
           abs_=st.floats(min_value=0.0, max_value=1.0))
    @settings(max_examples=300)
    def test_isclose_custom_tolerances(self, a, b, rel, abs_):
        assume(not math.isnan(rel) and not math.isnan(abs_))
        assert _m.isclose(a, b, rel, abs_) == math.isclose(a, b, rel_tol=rel, abs_tol=abs_)

    @given(x=all_floats)
    @settings(max_examples=400)
    def test_frexp(self, x):
        assert same_float(_m.frexp(x), math.frexp(x))

    @given(x=all_floats)
    @settings(max_examples=400)
    def test_ulp(self, x):
        assert same_float(_m.ulp(x), math.ulp(x))

    @given(x=all_floats, y=all_floats)
    @settings(max_examples=1000)
    def test_nextafter(self, x, y):
        assert same_float(_m.nextafter(x, y), math.nextafter(x, y))

    def test_pi_matches_cpython(self):
        assert _m.pi == math.pi
