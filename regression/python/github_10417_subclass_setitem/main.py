class Loc:
    def __init__(self):
        self.items = [1, 2]

    def __getitem__(self, i: int) -> int:
        return self.items[i]

    def __setitem__(self, i: int, v: int) -> None:
        self.items[i] = v


class SubLoc(Loc):
    pass


locs = [Loc(), Loc()]
locs[0][1] = 5
assert locs[0][1] == 5
assert locs[1][1] == 2
