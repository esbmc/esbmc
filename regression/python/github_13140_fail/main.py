# #13140: a list in a tuple keeps its element type when its name is rebound.
def f() -> float:
    a = [1.5, 2.5]
    b = (a, (a := [7]))
    return b[0][1]


assert f() == 7
