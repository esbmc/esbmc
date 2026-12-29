# h.c is read after h.make() has run (#12764).
class D:

    def __init__(self):
        self.n = 2


class H:

    def __init__(self):
        self.c: D | None = None

    def make(self):
        self.c = D()
        return 1


def add(a, b):
    return a + b


h = H()
assert add(h.make(), h.c.n) == 4
