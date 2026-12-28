shapes = [(), (1, )]
n = 0
for c in shapes:
    n += len(c)
assert n == 1

pairs = [(1, ), (2, 3)]
total = 0
for t in pairs:
    total += t[0] + len(t)
assert total == 6

p = (1, )
p: tuple[int, int] = (1, 2)
assert len(p) == 2 and p[1] == 2

q: tuple[int, int] = (7, )
assert len(q) == 1
