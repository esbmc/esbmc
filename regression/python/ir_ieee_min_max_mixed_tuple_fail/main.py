def smallest(a: int, x: float) -> None:
    # min() returns the int, which no float equals.
    assert min((x, a)) != -(2**53) - 1


smallest(-(2**53) - 1, 0.5)
