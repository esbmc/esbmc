class D:

    def val(self):
        return 2


class H:

    def __init__(self):
        self.t = ""
        self.c: D | None = None


h = H()
r = h.t == "" and h.c.val() == 2
