# #13679: a method parameter annotated C passed a C and a D.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class K:

    def call(self, o: C) -> int:
        return o.val()


k = K()
assert k.call(C()) == 1
assert k.call(D()) == 2
