# The magnitude of the smallest 64-bit int does not fit 64 bits.
low, count = sorted([(3, 1), (-9223372036854775808, 2)])[0]
assert low < 0 and count == 2
