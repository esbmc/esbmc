# n += 1 stores 2**53 + 1, which a double cannot hold.
halve = False
n = 9007199254740992
n += 1
if halve:
    n /= 2
assert n == 9007199254740993
