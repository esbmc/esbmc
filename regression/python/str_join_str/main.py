def spaced(s: str, sep: str) -> str:
    return sep.join(s)


word = 'xy'
assert ''.join('ba') == 'ba'
assert '-'.join('abc') == 'a-b-c'
assert ','.join(word) == 'x,y'
assert ''.join('') == ''
assert spaced('abc', ', ') == 'a, b, c'
assert len(spaced('', '-')) == 0
