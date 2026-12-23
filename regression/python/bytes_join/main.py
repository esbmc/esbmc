x = b" ".join([b"a", b"b"])
assert x == b"a b"
assert len(x) == 3
assert b"".join([b"ab", b"c"]) == b"abc"
l = [b"x", b"y", b"z"]
assert b", ".join(l) == b"x, y, z"
t = b"-".join((b"a", b"bc"))
assert t == b"a-bc"
assert t[1] == 45
assert b"-".join([b"q"]) == b"q"
assert b"-".join([]) == b""
