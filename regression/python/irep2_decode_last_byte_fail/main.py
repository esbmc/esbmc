b: bytes = b"ab\x80"[0:3]
s = b.decode()
assert s[0] == "a"
