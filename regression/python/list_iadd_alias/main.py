def append_two(b: list) -> None:
    b += [2]


a = [1]
b = a
b += [3]
assert a == [1, 3]

c = [1]
append_two(c)
assert c == [1, 2]

d = ['x']
e = d
for i in range(2):
    e += ['y']
assert len(d) == 3
