class A:
    def __init__(self, n: int) -> None:
        self.k = n


class Cell:
    def __init__(self, val):
        self.value = val


c1 = Cell(A(4))
c2 = Cell("s")
c3 = Cell(2.5)
assert c1.value.k == 4
assert c2.value == "s"
assert c3.value > 2.0
assert c1.value.k + 1 == 5
