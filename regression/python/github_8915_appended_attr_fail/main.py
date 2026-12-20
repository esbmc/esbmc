# Issue #8915: neighbours is filled only by appending Squares, so head()
# resolves, and the final value of timestamp is 0.
class Square:

    def __init__(self):
        self.timestamp = 1
        self.neighbours = []

    def head(self):
        return self


def useful(square):
    for neighbour in square.neighbours:
        r = neighbour.head()
        r.timestamp = 0


a = Square()
a.neighbours.append(a)
useful(a)
assert a.timestamp == 1
