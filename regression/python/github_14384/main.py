class Point:

    def __init__(self, x: int, y: int) -> None:
        self.x = x
        self.y = y

    def blend(self, other: "Point", k: int) -> "Point":
        p = Point(self.x * k + other.x, self.y)
        return p


points = [Point(1, 2), Point(3, 4)]
points[0] = points[0].blend(points[1], 2)
points[1] = points[1].blend(points[0], 1)
assert points[0].x == 5 and points[0].y == 2
assert points[1].x == 8
