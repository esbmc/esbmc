import random


class D:

    def val(self):
        return 2


class H:

    def __init__(self, flag):
        self.c: D | None = None
        if flag:
            self.c = D()

    def get(self):
        if self.c is None:
            return 0
        return self.c.val()


flag = random.random() < 0.5
h = H(flag)
assert h.get() == (2 if flag else 0)
if flag:
    assert h.c.val() == 2
else:
    try:
        h.c.val()
        assert False
    except AttributeError:
        pass
