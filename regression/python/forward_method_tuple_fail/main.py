class Box:

    def __init__(self, n: int):
        self.size = self.grown(n)

    def area(self) -> int:
        width, height = self.grown(1)
        return width * height

    def grown(self, by: int):
        return (by + 1, 3)


box = Box(4)
assert box.area() == 6
assert box.size[0] == 4
