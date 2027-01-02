c = 0


def g(k: int) -> None:
    global c
    c += k


l = [1]
l[0] = g(3)
assert c == 0
