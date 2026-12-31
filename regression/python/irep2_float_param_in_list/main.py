def has(xs: list[float], v: float) -> bool:
    return v in xs


values = [1.5, 2.5]
assert has(values, 1.5)
assert not has(values, 1.0)
