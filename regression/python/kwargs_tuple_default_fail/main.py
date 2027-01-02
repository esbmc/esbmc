class Surface:

    def __init__(self, **kwargs):
        self.colour = kwargs.get("colour", (1, 1, 1))


class Checkerboard(Surface):

    def __init__(self, **kwargs):
        Surface.__init__(self, **kwargs)
        self.other = kwargs.get("other", (0, 0.5, (3, "a")))


board = Checkerboard()
assert board.other[1] == 0.5 and board.other[2][0] == 3
assert board.colour[2] == 2
