a = [2]
b = a
b.append(1.0)
assert a.count(1) == 1
assert a.count(2.0) == 1

c = [1]
d = c
d.append(True)
d.append(2.5)
assert c.count(1.0) == 2
assert c.count(True) == 2
assert c.count(2.5) == 1
assert c.count(3) == 0
