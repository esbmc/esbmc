class Valve:
    limit = 4

    def __init__(self) -> None:
        self.level = 1


assert Valve().limit == 4
