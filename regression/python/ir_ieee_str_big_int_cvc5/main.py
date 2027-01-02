x: int = 2**64
assert str(x) == "18446744073709551616"
y: int = 2**63
assert str(y) == "9223372036854775808"
assert len(str(y)) == 19
