x = 2**70
y = -(2**70)
assert (x ^ 1) == x + 1
assert (x | 1) == x + 1
assert (x & x) == x
assert (x & 255) == 0
assert (y & -1) == y
assert (x ^ x) == 0
