# list.index and list.remove compare numbers by value, as `in` does.
xs = [1, 2, 3]
assert 2.0 in xs
assert xs.index(2.0) == 1
assert xs.index(3.0, 1) == 2

ys = [1.5, 2.0]
assert ys.index(2) == 1

xs.remove(2.0)
assert len(xs) == 2
assert xs[1] == 3

missing = False
try:
    ys.index(1)
except ValueError:
    missing = True
assert missing
