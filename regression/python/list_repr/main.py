a = [1, 2]
assert str(a) == "[1, 2]"
assert f"{a}" == "[1, 2]"
assert repr(a) == "[1, 2]"
b = []
assert str(b) == "[]"
b.append("it's")
b.append('x')
b.append(True)
b.append(1.5)
assert repr(b) == "[\"it's\", 'x', True, 1.5]"
assert str(tuple([4])) == "(4,)"
assert f"{tuple([4, 5])!r}" == "(4, 5)"
