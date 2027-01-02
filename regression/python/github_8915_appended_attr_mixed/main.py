# Issue #8915: an int is appended too (then popped, so CPython runs), so the
# element class is not known.
class Square:

    def __init__(self):
        self.neighbours = []

    def head(self):
        return self


def useful(square):
    for neighbour in square.neighbours:
        neighbour.head()


a = Square()
a.neighbours.append(a)
a.neighbours.append(3)
a.neighbours.pop()
useful(a)
