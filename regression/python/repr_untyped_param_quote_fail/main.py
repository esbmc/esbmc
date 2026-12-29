def show_f(x):
    return f'{x!r}'


assert show_f(None) == 'None'
assert show_f('ab') == 'ab'
