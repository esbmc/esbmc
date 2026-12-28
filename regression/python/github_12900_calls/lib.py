def sum(*xs: int) -> int:
    t = 10
    for x in xs:
        t += x
    return t


def abs(v: int) -> int:
    return 0 - v


def largest() -> int:
    ys = sorted([1, 3, 2], key=abs)
    return ys[2]


def pow(v: int, w: int) -> int:
    return 77


class C:

    def pow(self) -> int:
        return 1


def local() -> int:
    abs = 8
    return abs
