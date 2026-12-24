from typing import Any


def label(xs: list[int], c: bool) -> int:
    y: Any = "abc" if c else xs[0]
    if c:
        assert y == "abd"
    return 1


assert label([7], True) == 1
