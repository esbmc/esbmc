# #13679: a C through a named receiver and a D through a temporary.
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
assert K().call(D()) == 2
