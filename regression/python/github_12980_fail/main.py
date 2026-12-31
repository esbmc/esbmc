class C:

    def __init__(self) -> None:
        self.v = 0


n = 0
o = C()
o.w = (n := n + 1)
assert o.w == 2
