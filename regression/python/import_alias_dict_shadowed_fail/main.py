from mod import mk as make


def mk() -> int:
    return 3


d = make()
assert mk() == 3
assert d[1.0] == 6
