g = "xy"


class K:

    def __init__(self) -> None:
        t = "ab"
        self.a = t
        self.b = g
        assert self.a == t


def make() -> str:
    return "ef"


class M:

    def __init__(self) -> None:
        self.a = self.b = make()


class L:

    def __init__(self, x: int) -> None:
        t = "ab"
        if x > 0:
            t = "cd"
        self.a = t


k = K()
j = K()
assert k.a == "ab"
assert k.a != "ac"
assert j.a == "ab"
assert k.b == "xy"
assert L(0).a == "ab"
assert L(1).a == "cd"
m = M()
assert m.a == "ef"
assert m.b == "ef"
