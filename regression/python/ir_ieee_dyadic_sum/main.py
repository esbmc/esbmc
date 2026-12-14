def f(c: bool) -> None:
    a = 1.0 if c else 0.5
    assert a + 1.0 >= 1.5


f(nondet_bool())
