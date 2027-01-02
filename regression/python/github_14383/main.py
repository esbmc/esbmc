class Surface(object):

    def __init__(self, **kwargs):
        self.colour = kwargs.get("colour", (1, 1, 1))
        self.weight = kwargs.get("weight", 2)


class Checkerboard(Surface):

    def __init__(self, **kwargs):
        Surface.__init__(self, **kwargs)
        self.other = kwargs.get("other", (0, 0, 0))
        self.size = kwargs.get("size", 1)


plain = Surface(colour=(1, 1, 0))
board = Checkerboard()
red = Checkerboard(colour=(5, 0, 0), size=3)
assert plain.colour[2] == 0 and plain.weight == 2
assert board.colour[2] == 1 and board.other[0] == 0 and board.size == 1
assert red.colour[0] == 5 and red.other[2] == 0
assert red.size == 3
