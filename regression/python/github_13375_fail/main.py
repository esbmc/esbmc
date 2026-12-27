# #13375: calling the result of a walrus binds the name, then calls the function.
def inc(a: int) -> int:
    return a + 1


assert (g := inc)(1) == 3
