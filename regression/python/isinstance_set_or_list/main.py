def is_list(x) -> bool:
    return isinstance(x, list)


def is_set(x) -> bool:
    return isinstance(x, set)


items = [1, 2]
unique = {1, 2}
both = unique | {3}
squares = {i * i for i in range(2)}
assert isinstance(items, list) and not isinstance(items, set)
assert isinstance(unique, set) and not isinstance(unique, list)
assert isinstance(both, set) and isinstance(squares, set)
assert isinstance(set(items), set) and isinstance(list(unique), list)
assert is_list(items) and not is_set(items)
assert not is_list(unique)
assert is_set(unique)
