from collections import Counter


def count_x(a: list[str]) -> int:
    c = Counter(a)
    return c["x"]


assert count_x(["x", "y", "x"]) == 1
