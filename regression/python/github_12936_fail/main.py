n = 0


def inc() -> int:
    global n
    n += 1
    return n


def add(a: int, b: int) -> int:
    return a + b


d = {"add": add}
assert d["add"](2, inc()) == 4
