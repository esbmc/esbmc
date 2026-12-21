from typing import Optional


class C:

    def __init__(self, n: int):
        self.n = n


o: Optional[C] = None
w = o or C(2)
v = o or C(4)
w.n = 9
# v is a different object from w: its n is still 4.
assert v.n == 9
