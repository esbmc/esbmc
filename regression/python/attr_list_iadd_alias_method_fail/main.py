class Box:
    def __init__(self) -> None:
        self.xs = [1]

    def add(self) -> None:
        self.xs += [2]


b = Box()
ys = b.xs
b.add()
assert len(ys) == 1
