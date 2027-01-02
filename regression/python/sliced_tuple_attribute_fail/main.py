class Path:

    def __init__(self) -> None:
        self.tail = (1, 2, 3)[-2:]


p = Path()
assert p.tail == (1, 2)
