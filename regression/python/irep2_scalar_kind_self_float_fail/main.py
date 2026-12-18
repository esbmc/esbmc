class C:
    def __init__(self) -> None:
        self.n = 2.5

    def get(self, k: int):
        if k == 0:
            return self.n
        return "x"


c = C()
k = nondet_int()
r = c.get(k)
if k == 0:
    assert r == 3.5
else:
    assert r == "x"
