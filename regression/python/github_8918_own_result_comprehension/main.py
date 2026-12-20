# Issue #8918: g builds its result with a comprehension, so its own result
# is a bare list until the parameter u is typed by the other call.
def part(t):
    i, u = t
    return i + u[0]


def g(u):
    return [part((i, u)) for i in range(2)]


assert g(g([1, 1])) == [1, 2]
