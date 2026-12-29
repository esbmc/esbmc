def total(xs: list[int], ys: list[int]) -> int:
    t: int = 0
    for a, b in zip(xs, ys):
        t = t + a * b
    for p in zip(xs, ys):
        t = t + p[0]
    return t


assert total([1, 2, 3], [4, 5]) == 17
