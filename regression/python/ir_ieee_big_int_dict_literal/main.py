# A dict value is compared with a literal past 64 bits.
d = {"k": 18446744073709551616}
assert d["k"] == 18446744073709551616
