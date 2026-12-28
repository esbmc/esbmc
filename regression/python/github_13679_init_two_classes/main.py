# #13679: Holder(C()) and Holder(D()) each keep their own class's method.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class Holder:

    def __init__(self, o: C):
        self.c = o


h = Holder(C())
h2 = Holder(D())
assert h.c.val() == 1
assert h2.c.val() == 2
