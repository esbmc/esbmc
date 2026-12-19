from typing import Optional


def head(xs: list[int], n: Optional[int]) -> list[int]:
    return xs[:n]


assert head([1, 2, 3], None) == [1, 2]
