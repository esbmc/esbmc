# A store in a loop reaches the slot a longer bytes took before it (#13014).
b = b"abc"
b = b"pqrst"
for i in range(1):
    b = b"uvwxy"
assert b[0] == 112
