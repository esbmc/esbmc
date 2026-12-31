class C:
    def __init__(self, v: int) -> None:
        self.v = v

    def get(self):
        if self.v > 0:
            return self.v
        return "neg"


o = C(3)
r = o.get()
assert r == "neg"
