class Box:
    def __init__(self) -> None:
        self.xs = [1]


b = Box()
ys = b.xs
b.xs += [2]
assert ys == [1]
