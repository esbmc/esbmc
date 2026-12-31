# #13679: a method parameter annotated C passed only a C runs C's method.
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
