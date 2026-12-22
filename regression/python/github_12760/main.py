# `p and q` and `p or q` give one of their operands, not a bool.
def both(p, q):
    return p and q


def either(p, q):
    return p or q


assert both(True, 3) == 3
assert both(False, 3) == 0
assert either(False, 7) == 7
assert either(True, 7) == 1
