from typing import Optional


def f(c: bool) -> Optional[complex]:
    if c:
        return 1 + 2j
    return None


def g(c: bool) -> complex | None:
    if c:
        return complex(3.0, 4.0)
    return None


def h(z: Optional[complex]) -> float:
    if z is None:
        return 0.0
    return z.imag


v = f(True)
assert v is not None
assert v.real == 1.0
assert v.imag == 2.0
assert f(False) is None
assert f(True) == 1 + 2j

w = g(True)
assert w is not None
assert w.real == 3.0
assert g(False) is None

assert h(None) == 0.0
assert h(1 + 5j) == 5.0
