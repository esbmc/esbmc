class Point:
    def __init__(self, x: int) -> None:
        self.x = x


p = Point(1)
match p:
    case Point(x=1):
        r = 1
    case _:
        r = 0
assert r == 1
