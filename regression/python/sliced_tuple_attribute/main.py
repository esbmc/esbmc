class Path:

    def __init__(self) -> None:
        parts = (1, 2, 3, 4)
        self.tail = parts[1:]
        self.ends = parts[::3]
        self.longer = parts + (5, )


p = Path()
assert p.tail == (2, 3, 4)
assert p.ends == (1, 4)
assert p.longer == (1, 2, 3, 4, 5)
