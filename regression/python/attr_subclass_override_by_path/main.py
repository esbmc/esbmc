import random


class C:
    def val(self):
        return 1


class D(C):
    def val(self):
        return 2


class Holder:
    def __init__(self, flag):
        if flag:
            self.c = C()
        else:
            self.c = D()


h = Holder(random.random() < 0.5)
r = h.c.val()
assert r == 1 or r == 2
