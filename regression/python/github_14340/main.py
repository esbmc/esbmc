class Base:

    def f(self) -> int:
        return 1

    def g(self) -> int:
        return self.f()


class Derived(Base):

    def f(self) -> int:
        return 2

    def g(self) -> int:
        return super().g()


class Third(Derived):

    def f(self) -> int:
        return 3


assert Base().g() == 1
assert Derived().g() == 2
assert Third().g() == 3
