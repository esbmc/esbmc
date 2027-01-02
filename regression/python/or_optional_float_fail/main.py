def scale(x: float | None = None) -> float:
    y = x or 2.5
    return y * 2


assert scale(1.0) == 5.0
