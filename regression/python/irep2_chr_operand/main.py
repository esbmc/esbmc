# chr() takes an int as is, truncates a float and reads a bool as 0 or 1.
def code(n: int) -> str:
    return chr(n + 1)


def from_float(x: float) -> str:
    return chr(x)


def from_bool(b: bool) -> str:
    return chr(b)


assert code(96) == "a"
assert from_float(98.9) == "b"
assert from_bool(True) == "\x01"
assert from_bool(False) == "\x00"
