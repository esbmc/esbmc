xs = [1, 2, 3]
n = 0
for x in xs:
    xs.append(4) if n == 0 else None
    xs = [9]
    n += x
assert n == 6
