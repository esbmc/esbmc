# github.com/esbmc/esbmc/issues/6242 (review finding #2)
# In CPython, Derived().go() == 2 holds. Derived gets its own copy of the
# __init__ that calls self.make() (#14340), so self.o holds a P1 or a P2. An
# attribute with instances of unrelated classes is not modelled, so this valid
# program is refused.
class P1:

    def val(self) -> int:
        return 1


class P2:

    def val(self) -> int:
        return 2


class Base:

    def make(self):
        return P1()

    def __init__(self):
        self.o = self.make()

    def go(self) -> int:
        return self.o.val()


class Derived(Base):

    def make(self):
        return P2()


assert Derived().go() == 2
