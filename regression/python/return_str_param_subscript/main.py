def first(d: str):
    res = [d[0]]
    return res[0]


def second(d: str):
    pair = [d[0], d[1]]
    return pair[1]


def last(d: str):
    tail = [d[-1]]
    return tail[0]


def head(d: str):
    part = [d[0:1]]
    return part[0]


def wrap(d: str):
    return [d[0]]


assert first('ab') == 'a'
assert second('ab') == 'b'
assert last('ab') == 'b'
assert head('ab') == 'a'
assert wrap('ab') == ['a']
