def has(x) -> bool:
    return x in ('a', None)


x = None
assert x in ('a', None)
assert not (x in ('a', 'b'))
assert None in ('a', None)
assert None not in ('a', 'b')
assert has(None)
assert has('a')
assert not has('b')
