def first(k: int, j: int) -> int:
    d = {k: 5, j: 6}
    return d[k]


assert first(1, 1) == 5
