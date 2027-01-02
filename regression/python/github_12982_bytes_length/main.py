# The left operand is read before a walrus binding bytes of another length
# (#12982).
b = b"ab"
c = b + (b := b"xyz")
assert c == b"abxyz"
