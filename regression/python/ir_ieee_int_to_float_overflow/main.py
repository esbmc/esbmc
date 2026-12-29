# 2 ** 1024 - 2 ** 970 is the least int CPython refuses to convert to a float.
a = 2**400
limit = a * a * 2**224 - a * a * 2**170


def raises(k: int, n: int) -> bool:
    try:
        if k == 0:
            y = float(n)
        elif k == 1:
            y = n * 0.5
        elif k == 2:
            y = 1.0 - n
        elif k == 3:
            y = n / 0.0
        elif k == 4:
            y = 2.0 % n
        else:
            y = n // 2.0
    except OverflowError:
        return True
    return False


for i in range(6):
    assert raises(i, limit)
assert raises(0, -limit)
assert not raises(0, limit - 1)
assert not raises(1, 1 - limit)
values = [limit, 3]
assert raises(0, values[0])
assert not raises(0, values[1])
