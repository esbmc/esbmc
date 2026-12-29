def field(data: bytes, start: int) -> int:
    return data.find(b",", start)


def blank(data: bytes) -> bool:
    return data.isspace()


line = b"a\x00,b,"
if nondet_bool():
    line = b"c\x00,d,"
assert field(line, 0) == 2
assert field(line, 3) == 4
assert field(line, 5) == -1
assert line.rfind(b",") == 4
assert line.index(44) == 2
assert line.count(b",") == 2
assert line.endswith(b",") and not line.endswith(b"b")
assert line.startswith(b"\x00", 1)
assert 44 in line and b"x" not in line
assert blank(b" \t") and not blank(b" a") and not blank(b"")
try:
    line.index(b"x")
    assert False
except ValueError:
    pass
