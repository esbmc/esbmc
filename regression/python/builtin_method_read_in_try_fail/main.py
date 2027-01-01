def has_append(a: list[int]) -> int:
    try:
        a.append
    except AttributeError:
        return 0
    return 1


assert has_append([1]) == 0
