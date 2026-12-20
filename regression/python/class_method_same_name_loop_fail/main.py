class A:

    def f(self, X: list[list[float]]) -> float:
        for row in X:
            return 1.0
        return 0.0


class B:

    def f(self, X: list[list[float]]) -> float:
        s: float = 0.0
        for row in X:
            s = s + 2.0 * row[0]
            i: int = 1
            while i < len(row):
                s = s + row[i]
                i = i + 1
        return s


assert B().f([[1.0, 3.0]]) == 6.0
