# #13230: a tuple local rebound by a walrus to a longer tuple.
def f() -> int:
    t = (1, 2)
    u = t + (t := (3, 4, 5))
    return len(u)


assert f() != 5
