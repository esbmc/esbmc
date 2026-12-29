class P:
    def __init__(self, x):
        self.x = x

    def add(self, other):
        return P(self.x + other.x)


class Q:
    def __init__(self):
        self.x = 0

    def add(self, other):
        return P(other.x)


class S:
    def __init__(self):
        self.points = [P(1), P(2)]

    def first(self):
        d = [self.points[i] for i in range(2)]
        d[1] = Q()
        d[0] = d[0].add(d[1])
        return d[0].x


assert S().first() == 1
