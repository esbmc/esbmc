def f(a: int, x: float, big: int) -> None:
    assert 1 < 2 < max(a, x)
    assert any(max(v, x) > 3.0 for v in [a, 5])
    # max(big, x) is not evaluated, so its int may be any.
    assert a == 4 or max(big, x) == 7
    assert not (a > 5 and max(big, x) == 7)
    n = 0
    while max(a, x) > 2.0:
        a = a - 1
        n = n + 1
    assert n == 2


f(4, 0.5, 2**53 + 1)
