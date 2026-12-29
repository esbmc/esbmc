# #13425: decode() of a bytes slice gives the str of its bytes.
b: bytes = b"abcde"[0:3]
s = b.decode()
assert s == "abc"
c = b"abcde"[1:4]
assert c.decode("ascii") == "bcd"
