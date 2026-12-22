# The operand's type picks the str(), int() and format-spec conversion.
def of_bool(b: bool) -> str:
    return str(b)


def of_float(x: float) -> str:
    return str(x)


def padded(n: int) -> str:
    return f"{n:05d}"


def to_int(b: bool) -> int:
    return int(b)


def parse(s: str, base: int) -> int:
    return int(s, base)


assert of_bool(True) == "True"
assert of_bool(False) == "False"
assert of_float(2.5) == "2.5"
assert str(1.5) == "1.5"
assert padded(123456) == "123456"
assert padded(-42) == "00-42"
assert to_int(True) + to_int(True) == 2
assert parse("ff", 16) == 255
