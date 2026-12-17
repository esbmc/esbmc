n: int = nondet_int()
if 0 <= n <= 2:
    assert "ab".rjust(n) == "ab"
    assert "ab".center(n) == "ab"
