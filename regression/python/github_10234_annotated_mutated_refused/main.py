# Issue #10234: the tuple's list is changed through an alias, so the element
# type its annotation gives is not trusted for the unpacking.
def f(x: tuple[list[int], int]):
    q = x[0]
    q[0] = "s"
    ([a, b], c) = x
    return a


assert f(([1, 2], 3)) == "s"
