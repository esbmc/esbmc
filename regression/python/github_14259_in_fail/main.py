squares = {1: 10, 2: 20}
if nondet_bool():
    assert (2, 20) not in squares.items()
else:
    pairs = set(squares.items())
    assert (1, 10) not in pairs
