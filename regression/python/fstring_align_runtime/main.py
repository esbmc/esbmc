def right(x: int) -> str:
    return f"{x:>3}"


def starred(x: int) -> str:
    return f"{x:*>4}"


def width(x: int) -> str:
    return f"{x:5}"


def zeros(x: int) -> str:
    return f"{x:05}"


assert len(right(5)) == 3
assert right(-5) == " -5"
assert starred(-5) == "**-5"
assert width(42) == "   42"
assert zeros(-5) == "-0005"
assert "{:>3}".format(5) == "  5"
