def get(xs: list[int], i: float) -> int:
    try:
        return xs[i]
    except TypeError:
        return -1


def head(xs: list[int], n: float) -> list[int]:
    try:
        return xs[:n]
    except TypeError:
        return []


def at(xs: list[int], i: int) -> int:
    return xs[i]


assert get([1, 2, 3], 1.0) == -1
assert len(head([1, 2, 3], 1.0)) == 0
assert at([1, 2, 3], 1) == 2
