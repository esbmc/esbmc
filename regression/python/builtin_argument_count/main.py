def raises(which: int) -> bool:
    try:
        if which == 0:
            len()
        elif which == 1:
            len([1], [2])
        elif which == 2:
            chr(65, 66)
        elif which == 3:
            isinstance(1)
        elif which == 4:
            any([True], [False])
        elif which == 5:
            divmod(7)
        elif which == 6:
            sorted([2, 1], 2)
    except TypeError:
        return True
    return False


calls = 0


def count() -> int:
    global calls
    calls += 1
    return 1


for i in range(7):
    assert raises(i)
assert not raises(7)

# The arguments are evaluated before the call fails.
try:
    abs(count(), count())
    assert False
except TypeError:
    assert calls == 2

# These numbers of arguments are fine.
assert len([1, 2]) == 2
assert divmod(7, 2) == (3, 1)
assert sorted([2, 1], reverse=True) == [2, 1]
assert sum([1, 2], 3) == 6
args = [[1, 2]]
assert len(*args) == 2
