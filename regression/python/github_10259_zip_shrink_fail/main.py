xs = [1, 2, 3]
ys = [4, 5, 6]
n = 0
for a, b in zip(xs, ys):
    xs.pop()
    n += 1
assert n == 3
