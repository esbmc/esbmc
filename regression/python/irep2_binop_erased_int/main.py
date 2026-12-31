# The dict lookup hides both callees, so their parameters have no type.
def scale(x):
    return x * 3


def scale_reversed(x):
    return 3 * x


handlers = {"a": scale, "b": scale_reversed}
n: int = 4
assert handlers["a"](n) == 12
assert handlers["b"](n) == 12
