def g():
    res = [5]
    return res[0]


def f(d: str):
    res = [d[0]]
    return res[0]


def h(d: list[float]):
    res = [d[0]]
    return res[0]


res = 3
assert f("ab") == "a"
assert g() == 5
assert h([2.5]) == 2.5
