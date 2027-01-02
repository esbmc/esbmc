def twice(n: int) -> int:
    return 2 * n


class Grid:

    def __init__(self, rows: list[list[int]], n: int) -> None:
        self.shape = (len(rows), len(rows[0]))
        self.start = (-1, -0.5)
        self.flags = (n > 2, not n)
        self.calls = (abs(-n), float(n), twice(n))
        x = n + 1
        self.width = x
        self.local = (x, self.width, 1 if n > 2 else 0)
        self.nested = ((1, -2), n)
        size: float = 5
        self.sizes = (size, 1)


g = Grid([[1, 2], [3, 4], [5, 6]], 3)
assert g.shape == (3, 2)
assert g.start == (-1, -0.5)
assert g.flags == (True, False)
assert g.calls == (3, 3.0, 6)
assert g.local == (4, 4, 1)
assert g.nested == ((1, -2), 3)
assert g.sizes == (5.0, 1)
