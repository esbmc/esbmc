# #13679: a method called through self runs D's override for a D.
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


assert K().run() == 2
