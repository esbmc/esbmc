def letters(s: str) -> list:
    return sorted(s)


def joined(s: str) -> str:
    r = ''
    for c in sorted(s):
        r = r + c
    return r


assert sorted('ba') == ['a', 'b']
assert sorted('') == []
assert sorted('ba', reverse=True) == ['b', 'a']
assert ''.join(sorted('cba')) == 'abc'
assert letters('cab')[0] == 'a'
assert joined('cab') == 'abc'
