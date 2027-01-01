class Base:

    def __init__(self) -> None:
        self.start = self.unit()

    def twice(self) -> int:
        return self.once() + self.once()

    def once(self) -> int:
        return self.unit()

    def even(self, n: int) -> int:
        if n == 0:
            return self.unit()
        return self.odd(n - 1)

    def odd(self, n: int) -> int:
        if n == 0:
            return 0
        return self.even(n - 1)

    def unit(self) -> int:
        return 1


class Copied(Base):

    def __init__(self) -> None:
        super().__init__()

    def thrice(self) -> int:
        return self.twice() + self.once()

    def unit(self) -> int:
        return 5


class Written(Base):

    def once(self) -> int:
        return self.unit() + 1

    def unit(self) -> int:
        return 7


c = Copied()
assert c.start == 5
assert c.twice() == 10
assert c.thrice() == 15
assert c.even(2) == 5
assert Written().once() == 8
assert Base().twice() == 2
