# A tuple read out of a list that also holds other types.
class A:

    def __init__(self, v: int) -> None:
        self.v = v


xs = [(1, 2), 5, ("ab", 3)]
assert isinstance(xs[0], tuple)
assert xs[2][1] == 3
first = xs.pop(0)
assert first[1] == 2

joined = [(1, 2)] + [("ab", 3)]
assert joined[1][0] == "ab"

ys = [(1, None), (2, "b")]
zs = ys[:]
assert zs[0][1] is None

objects = [(1, A(3)), (2, 4)]
assert objects[0][1].v == 3
