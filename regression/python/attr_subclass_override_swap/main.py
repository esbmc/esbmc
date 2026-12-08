class C:
    def val(self):
        return 1


class D(C):
    def val(self):
        return 2


class Holder:
    def __init__(self):
        self.c = C()

    def swap(self):
        self.c = D()


h = Holder()
h.swap()
assert h.c.val() == 1
