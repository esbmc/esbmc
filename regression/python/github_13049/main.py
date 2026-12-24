# An attribute only the class binds is read through the class until
# __init__ stores it on the instance, as in CPython.
class P:
    x = 0

    def __init__(self) -> None:
        self.x += 1


class Q:
    y = 5

    def __init__(self) -> None:
        self.y = self.y * 2


class R:
    z = 1

    def __init__(self, c: bool) -> None:
        if c:
            self.z = 10
        self.z += 1


class S:
    w = 2.5

    def __init__(self) -> None:
        self.w = 1.0
        self.w += 1.0


p = P()
assert p.x == 1
assert P.x == 0
assert P().x == 1
assert Q().y == 10
assert R(True).z == 11
assert R(False).z == 2
assert S().w == 2.0
