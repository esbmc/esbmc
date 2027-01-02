# CPython: AssertionError, 2**64 is not 0.
high, count = sorted([(2**64, 1), (3, 2)])[1]
assert high == 0
