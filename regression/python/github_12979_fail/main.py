class A:

    def __init__(self) -> None:
        self.v = 4


x = (a := A())
x.v = 5
assert a.v == 4
