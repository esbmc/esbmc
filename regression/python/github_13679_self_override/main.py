# #13679: a self call reaches a subclass's override of the method.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class K:

    def call(self, o: C) -> int:
        return 0

    def run(self) -> int:
        return self.call(D())


class K2(K):

    def call(self, o: C) -> int:
        return o.val()


assert K2().run() == 2
