# #13679: a D at module level and a C in a def, for one parameter annotated C.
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
assert k.call(D()) == 2


def main() -> None:
    assert k.call(C()) == 1


main()
