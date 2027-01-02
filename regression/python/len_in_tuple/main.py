best = (0, 0)
for word in [[1, 2], [3]]:
    if len(word) > best[1]:
        best = (1, len(word))
assert best == (1, 2)

xs = [1, 2]
pairs = [(5, 5), (len(xs), 0)]
assert (2, 0) in pairs
