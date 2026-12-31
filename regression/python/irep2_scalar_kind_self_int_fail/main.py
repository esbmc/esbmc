class C:
    def __init__(self) -> None:
        self.n = 7

    def get(self, k: int):
        if k == 0:
            return self.n
        return "x"


c = C()
k = nondet_int()
r = c.get(k)
if k == 0:
    assert r == 8
else:
    assert r == "x"
