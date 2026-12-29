# Issue #11247: unpacking a non-literal value in a class body was rejected.
T = (1, 2)


def pair() -> tuple[int, int]:
    return (5, 6)


class P:
    A, B = T
    C, D = range(3, 5)
    E, F = pair()
    (G, H), I = ((7, 8), 9)
    [J, K] = [10, 11]
    L, *M = T

    def total(self) -> int:
        return self.A + self.F


assert P.B == 2
assert P.A == 1 and P.C == 3 and P.D == 4
assert P.E == 5 and P.H == 8 and P.I == 9 and P.K == 11 and P.L == 1
assert P().total() == 7
