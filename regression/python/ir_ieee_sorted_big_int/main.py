# sorted() of constants is folded; an int beyond 64 bits keeps its value.
ints = sorted([2**64 + 5, 7, 2**64], reverse=True)
assert ints[0] == 2**64 + 5
assert ints[1] == 2**64
assert ints[2] == 7
assert sorted([3, 2**63])[1] == 2**63
