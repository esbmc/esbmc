def f(a: int, x: float) -> None:
    # max() returns the int 2**53, but the sum is computed on a float.
    assert max(a, x) + 1 == 2**53


f(2**53, 0.5)
