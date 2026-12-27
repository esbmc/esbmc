# #13230: a list local read ahead of a walrus that rebinds it to an int.
def f() -> int:
    x = [1, 2]
    y = x * (x := 2)
    return len(y)


assert f() == 4
