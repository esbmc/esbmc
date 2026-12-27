# #13140: a list in a tuple keeps its element type when its name is rebound.
def f() -> float:
    a = [1.5, 2.5]
    b = (a, (a := [7]))
    return b[0][1]


def g() -> float:
    a = [1.5, 2.5]
    b = (a, 1)
    a = [7]
    return b[0][1] + b[1]


def h() -> int:
    a = [1.5]
    b = (a, 1)
    a.append(3)
    return b[0][1]


assert f() == 2.5
assert g() == 3.5
assert h() == 3
