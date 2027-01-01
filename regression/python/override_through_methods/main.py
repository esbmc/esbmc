class Shape:

    def __init__(self) -> None:
        self.size = self.start()

    def start(self) -> int:
        return 1

    def area(self) -> int:
        return self.size

    def twice(self) -> int:
        return 2 * self.area()

    def report(self) -> int:
        return self.twice() + 1


class Square(Shape):

    def start(self) -> int:
        return 3

    def area(self) -> int:
        return self.size * self.size


assert Shape().report() == 3
assert Square().size == 3
assert Square().report() == 19
