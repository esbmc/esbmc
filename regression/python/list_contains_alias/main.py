def grow(xs: list) -> None:
    xs.append(1.0)


a = [2]
b = a
b.append(1.0)
assert 1 in a

c = [2]
grow(c)
assert 1 in c

d = [2, 3]
assert 2 in d
assert 4 not in d
