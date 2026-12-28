# A bytes rebound to one of another length keeps the values read before (#13014).
b = b"abc"
x = b[0]
b = b"pqrst"
assert x != 97
