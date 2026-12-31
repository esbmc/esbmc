# CPython: AssertionError, 2**64 is not 0.
ints = sorted([2**64, 1])
assert ints[1] == 0
