class D:

    def val(self):
        return 2


class H:

    def __init__(self, flag):
        self.c: D | None = None
        if flag:
            self.c = D()

    def get(self):
        return self.c.val()


assert H(True).get() == 2
assert H(False).get() == 2
