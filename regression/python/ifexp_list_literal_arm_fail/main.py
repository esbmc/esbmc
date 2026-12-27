def first_doubled(x: list[float]) -> float:
    w = [1.0, 2.0] if len(x) == 2 else x[:]
    w[0] = w[0] * 2.0
    return w[0]


assert first_doubled([7.0, 8.0]) != 2.0
