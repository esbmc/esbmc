def width(n: int) -> int:
    c = (1, )
    for _ in range(n):
        c = (1, 2)
    return len(c)


assert width(0) == 1
