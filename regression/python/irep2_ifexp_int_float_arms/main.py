# Arms of an int and a float join as a float, even where a bool is expected.
def pick(c: bool) -> None:
    assert (1 if c else 2.5) > 0.5
    assert (2.5 if c else 1) < 3
    assert (1 if c else 0.25) == (1.0 if c else 0.25)
    assert (0.25 if c else 1) == (0.25 if c else 1.0)


pick(nondet_bool())
