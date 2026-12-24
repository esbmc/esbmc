def lookup(d: dict[str, str], k: str) -> str:
    v = d.get(k)
    if v is None:
        return 'none'
    return v


d = {'k': 'ab'}
assert d.get('z') is None
assert d.get('k') is not None
v = d.get('z')
assert v is None
assert len(d.get('k')) == 2
assert lookup(d, 'k') == 'ab'
assert lookup(d, 'z') == 'none'
