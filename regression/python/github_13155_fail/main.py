# #13155: a list in an annotated tuple parameter reads its element type.
def g(u: tuple[list[float], int]) -> float:
    return u[0][0]


assert g(([1.5, 2.5], 1)) == 2.5
