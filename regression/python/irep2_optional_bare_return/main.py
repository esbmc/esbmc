# A bare return in a function returning an Optional yields None.
def positive(x: int) -> int | None:
    if x > 0:
        return x
    return


x: int = nondet_int()
r = positive(x)
if r is None:
    assert x <= 0
else:
    assert r == x
