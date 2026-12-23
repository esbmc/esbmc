c = 0


def t() -> int:
    global c
    c += 1
    return c


a = b = t()
assert c == 1
assert a == 1 and b == 1

# The value is read before the first target is bound.
a = b = a + 1
assert a == 2 and b == 2

# Every target names the one object.
xs = ys = [1]
xs.append(2)
assert len(ys) == 2
