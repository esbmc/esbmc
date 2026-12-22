class D:

    def val(self):
        return 2


class H:

    def __init__(self):
        self.c: D | None = None


h = H()
r = h.c.val()
assert r == 2
