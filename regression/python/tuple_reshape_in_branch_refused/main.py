def width(wide: bool) -> int:
    c = (1, )
    if wide:
        c = (1, 2)
    return len(c)


assert width(False) == 1
