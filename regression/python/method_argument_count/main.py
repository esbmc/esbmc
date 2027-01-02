def raises(which: int) -> bool:
    d = {1: 2}
    s = {1, 2}
    x = [3, 1]
    try:
        if which == 0:
            d.get(1, 2, 3)
        elif which == 1:
            d.setdefault(1, 2, 3)
        elif which == 2:
            d.pop(1, 2, 3)
        elif which == 3:
            d.keys(1)
        elif which == 4:
            d.values(1)
        elif which == 5:
            d.items(1)
        elif which == 6:
            x.clear(1)
        elif which == 7:
            s.clear(1)
        elif which == 8:
            s.pop(1)
    except TypeError:
        return d == {1: 2} and len(s) == 2 and x == [3, 1]
    return False


calls = 0


def key() -> int:
    global calls
    calls += 1
    return 1


for i in range(9):
    assert raises(i)
d = {1: 2}
try:
    d.get(key(), 2, 3)
except TypeError:
    calls += 10
try:
    {1, 2}.pop(0)
except TypeError:
    calls += 10
assert calls == 21
assert d.get(1, 5) == 2
assert d.pop(3, 4) == 4
assert list(d.keys()) == [1]
