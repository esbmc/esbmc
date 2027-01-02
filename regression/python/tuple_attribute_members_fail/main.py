class Cell:

    def __init__(self, xs: list[int]) -> None:
        self.position = (-1, len(xs))


c = Cell([4, 5])
assert c.position == (-1, 1)
