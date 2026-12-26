def parse(text: str, base: int = 10) -> int:
    return int(text, base)


MAX: int = 9223372036854775807

assert parse("9223372036854775807") == MAX
assert parse("-9223372036854775808") == -MAX - 1
assert parse("7fffffffffffffff", 16) == MAX
assert parse("-8000000000000000", 16) == -MAX - 1

raised: bool = False
try:
    parse("99999999999999999999x")
except ValueError:
    raised = True
assert raised
