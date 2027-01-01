# #13679: a D passed on through self from a call in a def.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class K:

    def call(self, o: C) -> int:
        return o.val()

    def run(self, x: C) -> int:
        return self.call(x)


def main() -> None:
    k = K()
    assert k.run(D()) == 2


main()
