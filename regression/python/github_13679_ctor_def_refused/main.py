# #13679: an unannotated constructor parameter passed a C and a D in a def.
class C:

    def val(self):
        return 1


class D(C):

    def val(self):
        return 2


class Holder:

    def __init__(self, o):
        self.v = o.val()


def main() -> None:
    assert Holder(C()).v == 1
    assert Holder(D()).v == 2


main()
