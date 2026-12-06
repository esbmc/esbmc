class Box:
    def __init__(self):
        self.items = [1, 2, 3, 4]

    def __getitem__(self, i: int) -> int:
        return self.items[i]


class Holder:
    def __init__(self):
        self.box = Box()


hs = [Holder()]
assert hs[0].box[2] == 4
