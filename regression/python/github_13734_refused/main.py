data = b"abc"
if nondet_bool():
    data = b"xbc"
assert data.upper() == b"XBC"
