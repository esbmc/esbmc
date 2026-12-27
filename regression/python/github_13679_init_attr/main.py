# #13679: a D stored from an __init__ parameter annotated C keeps D's methods.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class Holder:

    def __init__(self, o: C):
        self.c = o


h = Holder(D())
assert h.c.val() == 2
