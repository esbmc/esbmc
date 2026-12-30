counter = [2]


def read() -> int:
    return counter[0]


def write(value: int) -> None:
    counter[0] = value


write(7)
assert read() != 7
