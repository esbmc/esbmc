b: bytes = b"ab\x7f"[0:3]
s = b.decode()
assert s[0] == "a"
