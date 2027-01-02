d = {1: (1, 2)}


def store(x: dict) -> None:
    x[1] = (2.5, 8)


store(d)
pair = d.copy()[1]
assert pair[0] != 2.5
