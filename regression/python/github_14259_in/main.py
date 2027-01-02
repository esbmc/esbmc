squares = {1: 10, 2: 20}
assert (2, 20) in squares.items()
assert (2, 10) not in squares.items()

pairs = set(squares.items())
assert len(pairs) == 2
assert (1, 10) in pairs
