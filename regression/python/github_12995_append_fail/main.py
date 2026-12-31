def add(a: int, b: int) -> int:
    assert a + b != 6
    return a + b


def sub(a: int, b: int) -> int:
    return a - b


ops = {"op": add}


def swap() -> int:
    ops["op"] = sub
    return 1


xs = []
xs.append(ops["op"](5, swap()))
