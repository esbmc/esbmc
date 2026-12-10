class Square:
    def __init__(self):
        self.timestamp = 1
        self.neighbours = []

    def find(self):
        return self

def useful(square):
    for neighbour in square.neighbours:
        r = neighbour.find()
        r.timestamp = 0

a = Square()
a.neighbours.append(a)
useful(a)
assert a.timestamp == 0
