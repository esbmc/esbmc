S = [([1.0, 2.0], 3.0), ([4.0, 5.0], 6.0)]
s = 0.0
for p in S:
    ([x1, y1], m1) = p
    s += x1 * m1
assert s == 28.0

T = [(["a", "bc"], 1), (["de", "f"], 2)]
n = 0
for q in T:
    ([u, v], k) = q
    n += len(u) * k
assert n == 5

