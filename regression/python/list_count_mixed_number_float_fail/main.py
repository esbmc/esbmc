a = [1]
b = a
b.append(True)
assert a.count(1.0) == 0
