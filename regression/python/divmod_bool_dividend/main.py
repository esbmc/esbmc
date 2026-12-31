# divmod treats a bool dividend as an int: divmod(True, 2) == (0, 1).


def f(b: bool, y: int) -> None:
    q, r = divmod(b, y)
    assert q == 0
    assert r == 1


f(True, 2)
