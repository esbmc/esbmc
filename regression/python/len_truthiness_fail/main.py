class C:

    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n


x = C(0)
if not x:
    assert False
