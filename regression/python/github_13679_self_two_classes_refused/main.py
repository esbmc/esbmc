# #13679: a C through a named receiver and a D through self.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class K:

    def call(self, o: C) -> int:
        return o.val()

    def run(self) -> int:
        return self.call(D())


k = K()
assert k.call(C()) == 1
assert k.run() == 2
