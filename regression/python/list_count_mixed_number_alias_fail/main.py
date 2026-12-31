a = [2]
b = a
b.append(1.0)
assert a.count(1) == 0
