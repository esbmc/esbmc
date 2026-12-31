text: str = "123456789012345678901234567890"
assert int(text) == 123456789012345678901234567890
assert int("-" + text) == -123456789012345678901234567890
assert int("ffffffffffffffffff", 16) == 2**72 - 1

raised: bool = False
try:
    int("99999999999999999999x")
except ValueError:
    raised = True
assert raised
