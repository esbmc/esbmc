class C:

    def __init__(self) -> None:
        self.v = 0


n = 0
o = C()
o.w = (n := n + 1)
assert o.w == 1
assert n == 1
o.v = (m := 5)
assert o.v == 5 and m == 5
