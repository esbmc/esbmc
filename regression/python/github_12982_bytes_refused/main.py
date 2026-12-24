# A walrus binding bytes of another length changes the left operand's storage
# (#12982).
b = b"ab"
c = b + (b := b"xyz")
assert c == b"abxyz"
