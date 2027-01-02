def scale(x: list[float], y: list[float]) -> list[float]:
    w = [x[0] * 1.0, x[1] * 1.0] if len(x) == 2 else x[:]
    for i in range(len(w)):
        w[i] = w[i] * y[i]
    return w


assert scale([1.0, 2.0], [3.0, 4.0]) != [3.0, 8.0]
