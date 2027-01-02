def drop(values) -> None:
    values.pop(0)


xs = [1, [2]]
drop(xs)
assert not (xs[0] == [2])
