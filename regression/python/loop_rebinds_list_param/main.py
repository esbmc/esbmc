def f(xs: list[int]) -> int:
    n = 0
    for x in xs:
        xs = [x]
        n += x
    return n


assert f([1, 2, 3]) == 6
