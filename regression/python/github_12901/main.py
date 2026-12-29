from lib import f
import lib as m

s = [f for f in (1, 2)]
assert s == [1, 2]
assert f() == 2

t = [m for m in (3, 4)]
assert t == [3, 4]
assert m.f() == 2


def g() -> int:
    return 5


u = [g + 1 for g in (6, 7)]
assert u == [7, 8]
assert g() == 5
