ages = {"bob": 7, "al": 3}
squares = {4: 16, 9: 81}
zero = {0: 1}

assert min(ages) == "al"
assert max(ages.keys()) == "bob"
assert set(squares) == {4, 9}
assert len(frozenset(squares)) == 2
assert tuple(squares) == (4, 9)
assert any(squares) and all(squares)
assert not any(zero) and not all(zero)
