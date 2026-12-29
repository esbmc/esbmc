def g(x: int, y: str) -> str:
    return "{0}-{1}-{0}".format(x, y)


def h(x: int) -> str:
    return "a{}b{v} {{}}".format(1, v=x)


n = 3
assert "{}".format(n) == "3"
assert g(7, "a") == "7-a-7"
assert h(5) == "a1b5 {}"
