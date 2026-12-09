import random


class C:
    def __init__(self):
        self.v = 1


class D(C):
    def __init__(self):
        self.v = 2


class Holder:
    def __init__(self, flag):
        if flag:
            self.c = C()
        else:
            self.c = D()


h = Holder(random.random() < 0.5)
assert h.c.v == 1 or h.c.v == 2
