class P:
    def __init__(self, x):
        self.x = x

    def add(self, other):
        return P(self.x + other.x)


class S:
    def __init__(self):
        self.points = [P(1), P(2)]

    def first(self):
        d = [self.points[i] for i in range(2)]
        return d[0]


assert S().first().x == 3
