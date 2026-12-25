class Box:
    def __init__(self) -> None:
        self.xs = [1]

    def add(self) -> None:
        self.xs += [3]


class Outer:
    def __init__(self) -> None:
        self.box = Box()


b = Box()
ys = b.xs
b.xs += [2]
assert ys == [1, 2]
b.add()
assert ys == [1, 2, 3]

o = Outer()
zs = o.box.xs
o.box.xs += [4]
assert zs == [1, 4]
