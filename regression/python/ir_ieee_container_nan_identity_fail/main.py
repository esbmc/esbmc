# Members compare by identity first, so a container holds the NaN put in it.
n: float = float("nan")
xs = [1.0, n]
assert n not in xs
assert [n] != [n]
assert n not in {1: n}.values()
assert not [n, 1.0] < [n, 2.0]

t = (1.0, n)
assert n not in t
assert t.count(n) == 0

assert [[n]] != [[n]]
