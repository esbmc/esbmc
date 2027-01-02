class Box:

    def __init__(self) -> None:
        self.values = [1.5, 2.5]

    def last(self) -> float:
        return self.values.pop()


b = Box()
assert b.last() == 1.5
