xs = [1, 2, 3]
ys = [4, 5, 6]
n = 0
for a, b in zip(xs, ys):
    xs.pop()
    n += 1
assert n == 2

ws = [1, 2, 3]
s = 0
for a, b in zip(ws, ys):
    ws = [9]
    s += a
assert s == 6
