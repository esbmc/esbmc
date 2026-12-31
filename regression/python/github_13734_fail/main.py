def last(data: bytes) -> bool:
    return data.endswith(b"bc")


def blank(data: bytes) -> bool:
    return data.isspace()


data = b"abc"
if nondet_bool():
    data = b"xbc"
which: int = nondet_int()
if which == 0:
    assert not last(data)
elif which == 1:
    assert data.find(b"c") != 2
elif which == 2:
    assert 99 not in data
elif which == 3:
    assert blank(b" a")
