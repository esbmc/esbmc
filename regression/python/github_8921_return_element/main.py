# Returning an element of a list mixing floats and strs, directly or through
# a call, from inside the loop over it (#8921).
def show(t):
    return t


def first_str(tokens):
    for token in tokens:
        if not isinstance(token, float):
            return show(token)
    return ''


def first_str_direct(tokens):
    for token in tokens:
        if not isinstance(token, float):
            return token
    return ''


assert first_str([3.0, '+']) == '+'
assert first_str_direct([2.5, '-']) == '-'
