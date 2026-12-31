class C:
    def __init__(self, v: int) -> None:
        self.v = v

    def get(self):
        if self.v > 0:
            return self.v
        return "neg"


o = C(3)
r = o.get()
assert isinstance(r, int)
assert r + 1 == 4
s = C(-2).get()
assert isinstance(s, str)
assert s == "neg"


class D:
    def __init__(self, name: str) -> None:
        self.name = name

    def label(self):
        if self.name:
            return self.name
        return 0


assert D("x").label() == "x"
assert D("").label() == 0
