# divmod(True, 2) is (0, 1), so the remainder is not 0.


def f(b: bool, y: int) -> None:
    q, r = divmod(b, y)
    assert r == 0


f(True, 2)
