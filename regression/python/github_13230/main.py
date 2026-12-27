# #13230: a tuple read ahead of a walrus that rebinds it to a longer tuple keeps its elements.
def f() -> int:
    t = (1, 2)
    u = t + (t := (3, 4, 5))
    assert u[1] == 2 and u[4] == 5
    return len(u)


assert f() == 5
t = (1, 2)
u = t + (t := (3, 4, 5))
assert len(u) == 5 and u[0] == 1 and t[2] == 5
