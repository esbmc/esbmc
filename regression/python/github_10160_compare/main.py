a = [2, 1]
assert a.sort() is None
assert a == [1, 2]
assert a.append(3) is None
assert None is a.remove(1)
assert a.reverse() == None
assert a == [3, 2]
