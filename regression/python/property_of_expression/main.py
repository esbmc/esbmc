class Box:

    def __init__(self, side: int) -> None:
        self.side = side

    @property
    def area(self) -> int:
        return self.side * self.side


class Shelf:

    def __init__(self, box: Box) -> None:
        self.box = box


def make(side: int) -> Box:
    return Box(side)


boxes = [Box(2), Box(3)]
named = {"a": Box(4)}
shelf = Shelf(Box(5))
assert boxes[1].area == 9
assert named["a"].area == 16
assert shelf.box.area == 25
assert Box(6).area == 36
assert make(7).area == 49
