def add(a: int, b: int) -> int:
    return a + b


def sub(a: int, b: int) -> int:
    return a - b


ops = {"op": add}


def swap() -> int:
    ops["op"] = sub
    return 1


assert ops["op"](5, swap() + 0) == 6
assert ops["op"](5, 1) == 4
