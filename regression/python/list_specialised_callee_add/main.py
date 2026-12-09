def h(u):
    return u[0] + u[0]


def g(u):
    return h(u)


assert g([1, 1]) == 2
assert g(["a"]) == "aa"
