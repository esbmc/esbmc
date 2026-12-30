class Base:

    def __init__(self, name: str) -> None:
        self.name: str = name
        self.total: int = 1

    def cost(self) -> int:
        return 1


class Left(Base):

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.total = self.total * 10

    def cost(self) -> int:
        return 10 + super().cost()


class Right(Base):

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.total = self.total + 5

    def cost(self) -> int:
        return 100 + super().cost()


class Both(Left, Right):

    def twice(self) -> int:
        return 2 * super().cost()


class Child(Both):

    def cost(self) -> int:
        return 7


both = Both("b")
assert both.name == "b"
assert both.total == 60
assert both.cost() == 111
assert both.twice() == 222
assert Child("c").cost() == 7
assert Child("c").twice() == 222
assert Left("l").cost() == 11
assert Left("l").total == 10


class Tax:

    def fee(self) -> int:
        return 10 + super().fee()


class Tip:

    def fee(self) -> int:
        return 100 + super().fee()


class Plain:

    def fee(self) -> int:
        return 1


class Meal(Tax, Tip, Plain):
    pass


assert Meal().fee() == 111
