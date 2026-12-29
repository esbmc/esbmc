# #13679: a D stored through a method parameter annotated C into a C attribute.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class Holder:

    def __init__(self):
        self.c = C()

    def put(self, o: C):
        self.c = o


h = Holder()
h.put(D())
assert h.c.val() == 2
