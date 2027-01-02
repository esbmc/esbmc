def some(i: int, x: float) -> bool:
    return any((i, x))


assert not some(0, 0.0)
assert some(0, 0.5)
assert some(2, 0.0)
