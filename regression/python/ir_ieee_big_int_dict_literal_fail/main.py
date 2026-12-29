# 2**64 and 2**64 + 1 round to the same float.
d = {"k": 18446744073709551616}
assert d["k"] == 18446744073709551617
