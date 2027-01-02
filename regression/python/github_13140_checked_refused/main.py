# #13140: a list in a tuple is checked to hold the element type taken for it.
def push(l: list) -> None:
    l.append("s")


def f() -> float:
    a = [1.5, 2.5]
    b = (a, 1)
    push(a)
    return b[0][2]


assert f() == "s"
