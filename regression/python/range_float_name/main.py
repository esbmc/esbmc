def f() -> int:
    x = 2.5
    try:
        for i in range(x):
            pass
        return 0
    except TypeError:
        return 1


y = 2.5
n = 0
try:
    for i in range(y):
        n += 1
except TypeError:
    n = -1
assert f() == 1
assert n == -1
