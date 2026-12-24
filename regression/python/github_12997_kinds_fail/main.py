# The base of pow() is the attribute's value before the exponent runs (#12997).
class Box:

    def __init__(self) -> None:
        self.v = 2

    def grow(self) -> int:
        self.v = 5
        return 2


box = Box()
assert pow(box.v, box.grow()) == 25
