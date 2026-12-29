def g(u):
    return [str(u[0])]


assert g(g([1, 1])) == ["1"]
