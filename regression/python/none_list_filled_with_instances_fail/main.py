class Point:
    def __init__(self, i):
        self.x = i

    def maximize(self, other):
        self.x = self.x if self.x > other.x else other.x
        return self


def maximize(points):
    best = points[0]
    for p in points[1:]:
        best = best.maximize(p)
    return best


def benchmark(n):
    points = [None] * n
    for i in range(n):
        points[i] = Point(i)
    return maximize(points)


assert benchmark(3).x == 1
