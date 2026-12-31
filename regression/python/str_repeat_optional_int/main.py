def pad(width: int | None = None) -> str:
    return "0" * (width or 1)


def pad_left(width: int | None = None) -> str:
    return (width or 1) * "ab"


def scale(x: float | None = None) -> float:
    y = x or 2.5
    return y * 2


assert pad() == "0"
assert pad(None) == "0"
assert pad(0) == "0"
assert pad(3) == "000"
assert pad_left(2) == "abab"
assert scale() == 5.0
assert scale(1.0) == 2.0
