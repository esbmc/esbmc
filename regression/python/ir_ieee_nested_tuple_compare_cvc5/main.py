# A tuple inside a tuple compares by content, whatever types hold its members.
def check(a: int, one: int, zero: float, nan: float) -> None:
    t = ((nan, 1), 2)
    assert t == t
    assert t <= t
    assert not t < t
    assert ((a, one), 2) == ((2**70, 1), 2)
    assert ((a, one), 2) != ((2**70 + 1, 1), 2)
    assert ((one, 1), 2) == ((1.0, True), 2)
    assert (((one, 1), 2), 3) == (((1.0, 1), 2), 3)
    assert ((one, 1), 2) != ((1, 1, 1), 2)
    assert ((zero, 1), 2) == ((-zero, 1), 2)
    assert ((a, one), 2) < ((2**70, 1), 3)
    assert ((a - 1, one), 3) < ((2**70, 1), 2)
    assert ((one, 1), 2) < ((1.0, 1), 3)
    assert ((zero, 1), 2) < ((-zero, 1), 3)
    assert ((one, 1), 2) < ((1, 1, 0), 1)


check(2**70, 1, 0.0, float("nan"))
