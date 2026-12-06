class Box:
    def __init__(self):
        self.items = [1, 2, 3, 4]

    def __getitem__(self, i: int) -> int:
        return self.items[i]

    def __setitem__(self, i: int, v: int) -> None:
        self.items[i] = v


class Holder:
    def __init__(self):
        self.box = Box()


hs = [Holder()]
hs[0].box[2] = 9
assert hs[0].box[2] == 9
assert hs[0].box[1] == 2
