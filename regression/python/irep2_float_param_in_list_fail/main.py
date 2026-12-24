def has(xs: list[float], v: float) -> bool:
    return v in xs


assert not has([1.5, 2.5], 1.5)
