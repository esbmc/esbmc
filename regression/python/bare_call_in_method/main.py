def area(width: int, height: int) -> int:
    return width * height


class Box:

    def __init__(self, sides: list[int]) -> None:
        self.sides = sides

    def area(self) -> int:
        return area(self.sides[0], self.sides[1])

    def sum(self) -> int:
        return sum(self.sides)

    def min(self) -> int:
        return min(self.sides)


box = Box([2, 3])
assert box.area() == 6
assert box.sum() == 5
assert box.min() == 2
