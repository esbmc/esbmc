def rev(s: str) -> str:
    return ''.join(reversed(s))


def base(digits: list) -> str:
    return ''.join(reversed(digits or '0'))


assert rev('ab') == 'ba'
assert rev('') == ''
assert list(reversed('abc')) == ['c', 'b', 'a']
assert base([]) == '0'
assert base(['1', '2']) == '21'
