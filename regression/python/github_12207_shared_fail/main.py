# GitHub #12207: a factory called inside another function is not copied, so
# its two closures share one capture cell; the cell must not be proved to hold
# the second value, since a5(3) is 8.
def make_adder(n):
    return lambda x: x + n


def make(n):
    return make_adder(n)


a5 = make(5)
a7 = make(7)
assert a5(3) == 10
