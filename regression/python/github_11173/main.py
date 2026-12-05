def f(n: int) -> int:
    return 1 << n


assert f(64) > 0
assert f(70) == 2**70
