# #13679: a method called on a temporary runs D's override for a D.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class K:

    def call(self, o: C) -> int:
        return o.val()


assert K().call(D()) == 2
