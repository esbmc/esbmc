x = [2, 1]
y = [5, 6]
out = []
for a, b in sorted(zip(x, y)):
    out.append(a * 10 + b)
assert out == [16, 25]
