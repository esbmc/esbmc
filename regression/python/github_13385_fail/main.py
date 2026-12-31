# #13385: a bytes repeated by an int is the bytes that many times over.
b = b"ab"
c = b * 2
assert c == b"abba"
