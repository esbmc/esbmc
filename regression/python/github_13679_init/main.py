# #13679: an __init__ parameter annotated C runs D's override for a D.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class Holder:

    def __init__(self, o: C):
        self.v = o.val()


h = Holder(D())
assert h.v == 2
