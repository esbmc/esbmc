def is_int(o) -> bool:
    return isinstance(o, int)


def is_str(o) -> bool:
    return isinstance(o, str)


assert not is_int(None)
assert not is_str(None)
