from collections import Counter


def count_x(a) -> int:
    c = Counter(a)
    return c["x"]


assert count_x({"x": 2}) == 2
