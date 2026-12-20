class Square:
    def __init__(self):
        self.timestamp = 1
        self.neighbours = []

    def head(self):
        return self

a = Square()
a.neighbours.append(a)
for neighbour in a.neighbours:
    r = neighbour.head()
    r.timestamp = 0
assert a.timestamp == 0
