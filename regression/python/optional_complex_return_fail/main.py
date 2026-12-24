from typing import Optional


def f(c: bool) -> Optional[complex]:
    if c:
        return 1 + 2j
    return None


v = f(True)
assert v is not None
assert v.imag == 3.0
