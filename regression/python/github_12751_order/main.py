class D:

    def __init__(self):
        self.n = 2

    def val(self):
        return 2


class H:

    def __init__(self):
        self.c: D | None = None

    def make(self):
        self.c = D()
        return 1


def add(a, b):
    return a + b


h = H()
r = {i: h.c.val() for i in range(2) if h.c is not None}
assert len(r) == 0
r = {i: h.c.n for i in range(2) if h.c is not None}
assert len(r) == 0
assert add(h.make(), h.c.val()) == 3
