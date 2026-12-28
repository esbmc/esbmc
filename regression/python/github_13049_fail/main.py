class P:
    x = 0

    def __init__(self) -> None:
        self.x += 1


p = P()
assert p.x == 0
