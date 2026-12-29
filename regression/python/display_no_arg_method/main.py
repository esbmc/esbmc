assert len({1, 2}.copy()) == 2
assert len([1, 2].copy()) == 2
{1, 2}.clear()
[1, 2].clear()
x = {1}.pop()
assert x == 1
y = [1, 2].pop()
assert y == 2
s = {1, 2}.copy()
assert len(s) == 2
t = {1, 2}
u = t.copy()
u.add(3)
assert len(u) == 3 and len(t) == 2
