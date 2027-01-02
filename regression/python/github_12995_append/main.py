def add(a: int, b: int) -> int:
    return a + b


def sub(a: int, b: int) -> int:
    return a - b


ops = {"op": add}


def swap() -> int:
    ops["op"] = sub
    return 1


xs = []
xs.append(ops["op"](5, swap()))
ops["op"] = add
ys = [ops["op"](i, swap()) for i in range(2)]
assert xs[0] == 6
assert ys[0] == 1
assert ys[1] == 0
