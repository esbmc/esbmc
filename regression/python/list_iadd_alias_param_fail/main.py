def append_two(b: list) -> None:
    b += [2]


a = [1]
append_two(a)
assert len(a) == 1
