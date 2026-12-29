data = b"abc"
which: int = nondet_int()
if which == 0:
    assert data.upper() != b"ABC"
elif which == 1:
    assert data.replace(b"b", b"x") != b"axc"
elif which == 2:
    assert b"a1".isalpha()
