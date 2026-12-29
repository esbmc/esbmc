class Square:

    def __init__(self, n):
        self.n = n

    def move(self):
        return self.n


class Board:

    def __init__(self):
        self.squares = [Square(1)]


b = Board()
b.squares.append(Square(5))
assert b.squares[1].move() == 5
