class Grid:
    def __init__(self):
        self.cells: list[list[list[float]]] = [[[1.5], [2.0]], [[3.0], [4.5]]]


g = Grid()
assert g.cells[1][1][0] == 4.5
assert g.cells[0][1][0] == 4.5
