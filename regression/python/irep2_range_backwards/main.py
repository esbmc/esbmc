start: int = 10
assert len(range(start, 1, 3)) == 0
empty: list[int] = list(range(start, 1, 3))
assert len(empty) == 0
