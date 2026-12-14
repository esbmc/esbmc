class A:

    def __init__(self) -> None:
        self.m: list[list[float]] = [[0.5]]
        self.v: list[list[int]] = [[1]]

    def first(self) -> float:
        for row in self.m:
            x: float = row[0]
            return x
        return 0.0


assert A().first() == 0.5
