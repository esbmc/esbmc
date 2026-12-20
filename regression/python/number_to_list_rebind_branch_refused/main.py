def wrap(axis: int, flag: bool) -> int:
    if flag:
        axis = [axis]
    return len(axis)


assert wrap(0, True) == 1
