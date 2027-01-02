# Members compare by identity first, so a tuple equals itself, NaN included.
def check(nan: float) -> None:
    t = (nan, 1)
    assert t != t


check(float("nan"))
