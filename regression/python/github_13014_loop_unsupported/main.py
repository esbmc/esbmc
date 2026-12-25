# A loop that restores the first length after a rebinding to another one is
# refused, as the length after the loop is not fixed (#13014).
b = b"abc"
b = b"pqrst"
for i in range(1):
    b = b"xyz"
assert b[0] == 120
