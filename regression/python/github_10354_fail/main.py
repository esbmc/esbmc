class Square:

    def __init__(self, n):
        self.n = n

    def move(self):
        return self.n


class Board:

    def __init__(self):
        self.squares = [Square(1)]


b = Board()
assert b.squares[0].move() == 2
