# pop() of None reports one error: the guards do not read the size of the list.
def take(xs: list[int] | None) -> int:
    try:
        return xs.pop(0)
    except IndexError:
        return 0


take(None)
