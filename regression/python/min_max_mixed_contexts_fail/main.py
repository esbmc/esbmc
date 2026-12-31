def f(a: int, x: float) -> None:
    # The int is 2**53 + 1 in the second test of the loop only.
    n = 0
    while 1 < max(a, x) <= 9007199254740992.0:
        a = a + 1
        n = n + 1
    assert n == 2


f(2**53, 0.5)
