# A pop() on a path not taken leaves the slice its elements' types.
def f(n: int) -> None:
    xs = [(1, 2), ("ab", 3)]
    if n > 0:
        xs.pop(0)
    else:
        ys = xs[0:1]
        assert ys[0][0] == 1


f(0)
