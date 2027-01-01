# An attribute may share its name with a function or a variable of the module.
def area(w: int, h: int) -> int:
    return w * h


def label(n: int) -> str:
    return "one" if n == 1 else "many"


limit = 3


class Box:

    def __init__(self, w: int, h: int):
        self.w = w
        self.area = area(w, h)
        self.label = label(w)
        self.limit = limit + w

    def grow(self, n: int) -> int:
        self.area = area(self.w, n)
        return area(self.area, 2)


def narrow(box: Box, n: int) -> int:
    box.limit = n
    return box.limit + limit


box = Box(2, 5)
assert box.area == 10
assert box.label == "many"
assert box.limit == 5
assert box.grow(7) == 14
assert box.area == 14
assert narrow(box, 1) == 4
assert box.limit == 1 and limit == 3
