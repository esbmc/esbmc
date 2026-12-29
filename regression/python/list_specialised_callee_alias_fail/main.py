def h(u):
    return str(u[0])


def g(u):
    return h(u)


k = g
assert g([1, 1]) == "1"
assert g(["2"]) == "2"
assert k([3]) == "4"
