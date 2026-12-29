class Base:

    def cost(self) -> int:
        return 1


class Left(Base):

    def cost(self) -> int:
        return 10 + super().cost()


class Right(Base):

    def cost(self) -> int:
        return 100 + super().cost()


class Both(Left, Right):
    pass


assert Both().cost() == 11
