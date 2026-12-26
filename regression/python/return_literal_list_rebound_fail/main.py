def g():
    res = [5]
    return res[0]


def f(d: str):
    res = [d[1]]
    return res[0]


assert g() == 5
assert f("ab") == "a"
