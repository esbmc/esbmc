def from_float(x: float) -> str:
    return chr(x)


assert from_float(98.9) == "c"
