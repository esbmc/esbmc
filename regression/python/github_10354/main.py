class Square:

    def __init__(self, n):
        self.n = n

    def move(self):
        return self.n


class Board:

    def __init__(self):
        self.squares = [Square(1), Square(2)]

    def at(self, pos):
        return self.squares[pos].move()


b = Board()
assert b.squares[0].move() == 1
assert b.at(1) == 2
