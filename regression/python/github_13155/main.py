# #13155: a list in an annotated tuple parameter reads its element type.
def g(u: tuple[list[float], int]) -> float:
    return u[0][0]


def h(u: tuple[int, list[float]]) -> float:
    return u[1][1] + u[0]


assert g(([1.5, 2.5], 1)) == 1.5
assert h((2, [1.5, 2.5])) == 4.5
