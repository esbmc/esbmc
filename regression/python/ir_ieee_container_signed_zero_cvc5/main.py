# 0.0 and -0.0 are equal, so either finds the other in a container.
z: float = -0.0
xs = [1.0, 0.0]
assert xs.count(z) == 1
assert xs.index(z) == 1
ys = [2.0]
ys.extend(xs)
assert ys.count(z) == 1
xs.remove(z)
assert len(xs) == 1

d = {0.0: 3}
assert d[z] == 3
assert {1: 0.0} == {1: z}
