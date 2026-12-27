# #13375: calling the result of a walrus binds the name, then calls the function.
def inc(a: int) -> int:
    return a + 1


def dbl(a: int) -> int:
    return a * 2


assert (g := inc)(1) == 2
assert g(5) == 6
assert (h := dbl)(3) == 6
