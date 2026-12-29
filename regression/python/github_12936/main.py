n = 0


def inc() -> int:
    global n
    n += 1
    return n


def add(a: int, b: int) -> int:
    return a + b


class H:

    def __init__(self) -> None:
        self.op = add


d = {"add": add}
assert d["add"](2, inc()) == 3
assert d["add"](inc(), 10) == 12
h = H()
assert h.op(2, inc()) == 5
ops = {"+": lambda a, b: a + b}
assert ops["+"](2, inc()) == 6
assert n == 4
