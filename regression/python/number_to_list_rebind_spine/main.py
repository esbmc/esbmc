def wrap(axis: int) -> int:
    axis = [axis, axis]
    return len(axis)


assert wrap(0) == 2
