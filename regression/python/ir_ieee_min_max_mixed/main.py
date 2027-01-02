def clamp(a: int, lo: float, hi: float) -> float:
    return min(max(a, lo), hi)


def largest(a: int, b: float, c: int) -> float:
    return max((a, b, c))


# 2**53 is the last int for which every smaller one is a float.
assert max(2**53 + 1, 0.5) == 2**53 + 1
assert clamp(2**53, 0.0, 1e18) == 2**53
assert clamp(-(2**53) - 1, 0.0, 1.0) == 0.0
assert clamp(7, 0.5, 2.5) == 2.5
assert largest(3, 2.5, -4) == 3
assert largest(-3, 2.5, True) == 2.5
