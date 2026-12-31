# #13385: a bytes repeated by an int is the bytes that many times over.
b = b"ab"
c = b * 2
assert c[0] == 97
assert c[3] == 98
assert len(c) == 4
assert c == b"abab"
assert b"xy" * 1 == b"xy"
