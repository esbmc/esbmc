class Base:

    def __init__(self) -> None:
        self.total: int = 1


class Left(Base):

    def __init__(self) -> None:
        super().__init__()
        self.total = self.total * 10


class Right(Base):

    def __init__(self) -> None:
        super().__init__()
        self.total = self.total + 5


class Both(Left, Right):

    def __init__(self) -> None:
        super().__init__()


assert Both().total == 10
