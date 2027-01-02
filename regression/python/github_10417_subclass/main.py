class Loc:
    def __init__(self):
        self.items = [1, 2]

    def __getitem__(self, i: int) -> int:
        return self.items[i]


class SubLoc(Loc):
    pass


locs = [Loc(), Loc()]
assert locs[1][1] == 2
