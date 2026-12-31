def g(x: str) -> bool:
    return x in ['a'] + ['b']


assert g('b') and g('a') and not g('z')
