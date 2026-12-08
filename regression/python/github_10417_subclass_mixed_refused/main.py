class Loc:
    def __init__(self):
        self.items = [1, 2]

    def __getitem__(self, i: int) -> int:
        return self.items[i]


class SubLoc(Loc):
    def __getitem__(self, i: int) -> int:
        return 7


locs = [Loc(), SubLoc()]
assert locs[1][1] == 7
assert locs[0][1] == 2
