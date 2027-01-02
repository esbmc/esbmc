def base(digits: list) -> str:
    return ''.join(reversed(digits or '0'))


assert base([]) == ''
