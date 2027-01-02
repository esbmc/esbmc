def length(flag: bool) -> int:
    items = [1]
    if flag:
        items = [2, 3]
    try:
        items.append
    except AttributeError:
        return -1
    return len(items)


assert length(True) == 2
assert length(False) == 1
