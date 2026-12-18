def check(n: int) -> None:
    assert n in range(n, n + 1000000)
    assert n + 999999 not in range(n, n + 1000000)


check(7)
