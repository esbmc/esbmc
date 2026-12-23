def is_list(a) -> bool:
    return isinstance(a, list)


assert not is_list(3)
assert not is_list([1, 2])
