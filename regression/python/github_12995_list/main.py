def add(a: int, b: int) -> int:
    return a + b


def sub(a: int, b: int) -> int:
    return a - b


ops = [add, sub]


def swap() -> int:
    ops[0] = sub
    return 1


assert ops[0](5, swap()) == 6
assert ops[0](5, 1) == 4
