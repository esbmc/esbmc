# 2**63 used to wrap to -2**63, which proved this.
text: str = "9223372036854775808"
n: int = int(text)
assert n < 0
