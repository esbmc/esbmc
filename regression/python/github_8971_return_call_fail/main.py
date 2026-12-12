def add(x, y):
    return x + y


def run(c):
    if c:
        x, y = 1, 2
    else:
        x, y = "a", "b"
    return add(x, y)


assert run(True) == 3
assert run(False) == "ba"
