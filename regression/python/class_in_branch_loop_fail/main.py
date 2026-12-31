class C:

    def __init__(self, n: int):
        self.n = n


c = nondet_bool()
if c:
    o = C(3)
    s = 0
    i = 0
    while i < o.n:
        s += 1
        i += 1
    assert s == 4
