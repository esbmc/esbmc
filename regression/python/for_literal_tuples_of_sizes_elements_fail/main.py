n = 0
for c in [(1, ), (2, 3)]:
    n += c[-1]
assert n == 3
