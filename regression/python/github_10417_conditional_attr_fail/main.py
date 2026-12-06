class Loc:
    def __init__(self):
        self.items = [1, 2]

    def __getitem__(self, i: int) -> int:
        return self.items[i]


class Frame:
    def __init__(self, c: bool) -> None:
        if c:
            self.loc: Loc = Loc()


fr = Frame(False)
assert fr.loc[1] == 2
