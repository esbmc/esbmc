from typing import Callable


def same(a: str, b: int) -> bool:
    return a == "ab"


def get() -> Callable[[str, int], bool]:
    return same


s = "cd"
assert get()(s, 1)
