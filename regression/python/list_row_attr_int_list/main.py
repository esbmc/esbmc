class A:

    def __init__(self) -> None:
        self.v: list[int] = [1]


def first(X: list[list[float]]) -> float:
    for row in X:
        x: float = row[0]
        return x
    return 0.0


assert first([[0.5]]) == 0.5
