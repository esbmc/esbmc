# As a double, 2**53 + 1 would compare equal to 2**53.
halve = False
equal = False
n = 9007199254740993
if n == 9007199254740992:
    equal = True
if halve:
    n /= 2
assert not equal
