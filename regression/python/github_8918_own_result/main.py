# Issue #8918: g is called with its own result, whose element type is
# settled only once the parameter u is typed by the other call.
def part(t):
    i, u = t
    return i + u[0]


def g(u):
    return [part((0, u))]


assert g(g([1, 1])) == [1]
x = g([2, 2])
assert g(x) == [2]
