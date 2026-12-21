def f(n: int) -> int:
    b = bytearray()
    b.append(n)
    return len(b)


def build(n: int) -> bytearray:
    out = bytearray(n)
    out[0] = 0x30
    return out


assert f(1) == 1
b = bytearray(b"\x01\x02")
assert len(b) == 2
assert b[0] == 1 and b[-1] == 2
b.append(3)
b.extend([4, 5])
assert 4 in b
b[1] = 255
assert b == bytearray([1, 255, 3, 4, 5])
s = 0
for v in b:
    s += v
assert s == 268
assert b.pop() == 5
z = build(3)
assert z[0] == 0x30 and z[2] == 0
assert isinstance(z, bytearray)
assert not bytearray()
try:
    b.append(256)
    assert False
except ValueError:
    pass
