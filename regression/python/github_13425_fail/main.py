# #13425: decode() of a bytes slice is checked against the wrong str.
b: bytes = b"abcde"[0:3]
s = b.decode()
assert s == "abd"
