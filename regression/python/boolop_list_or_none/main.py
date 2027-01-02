def nonempty(xs: list[int]):
    return xs or None


x = nonempty([1, 2])
assert len(x) == 2 and x[0] == 1

res = ["A", "B"]
y = res or None
assert len(y) == 2
assert y[0] == "A"

empty: list[int] = []
z = empty or None
assert z is None
assert not z
taken = 0
if z:
    taken = 1
assert taken == 0
