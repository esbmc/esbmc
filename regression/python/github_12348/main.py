from typing import Optional


def head(xs: list[int], n: Optional[int]) -> list[int]:
    return xs[:n]


def tail(xs: list[int], n: Optional[int]) -> list[int]:
    return xs[n:]


def clear_head(xs: list[int], n: Optional[int]) -> list[int]:
    xs[:n] = []
    return xs


assert head([1, 2, 3], 2) == [1, 2]
assert head([1, 2, 3], None) == [1, 2, 3]
assert head([1, 2, 3], -1) == [1, 2]
assert tail([1, 2, 3], 1) == [2, 3]
assert tail([1, 2, 3], None) == [1, 2, 3]
assert clear_head([1, 2, 3], 1) == [2, 3]
assert clear_head([1, 2, 3], None) == []
