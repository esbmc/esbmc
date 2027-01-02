def is_list(a) -> bool:
    return isinstance(a, list)


def is_seq(a) -> bool:
    return isinstance(a, (tuple, list))


assert is_list([1, 2])
assert not is_list(3)
assert not is_list((1, 2))
assert not is_list(None)
assert not is_list('ab')
assert is_seq([1])
assert is_seq((1, 2))
assert not is_seq(3)
