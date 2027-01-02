def show(x):
    return repr(x)


def show_f(x):
    return f'{x!r}'


def wrap(x=None):
    return f'<{x!r}>'


assert show(None) == 'None'
assert show_f(None) == 'None'
assert wrap() == '<None>'
assert show('a') == "'a'"
assert show_f('ab') == "'ab'"
