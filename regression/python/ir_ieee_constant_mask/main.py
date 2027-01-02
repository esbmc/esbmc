a: int = nondet_int()
assert (a & 15) + (a & -16) == a
assert (a & 0x70) % 16 == 0
assert (a | 1) % 2 == 1
assert (1 ^ a) != a
assert (a ^ -8) == a - 8 - 2 * (a & -8)
