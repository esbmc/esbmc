xs = [1, 2]
ys = [4, 5, 6, 7]
n = 0
for a, b in zip(xs, ys):
    if n == 0:
        xs.append(3)
    n += 1
assert n == 3
