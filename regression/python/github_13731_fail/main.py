# #13731: sort() orders tuples item by item, so (1, 2) does not stay behind (1, 3).
scores = [(1, 3), (0, 9), (1, 2)]
scores.sort()
assert scores[2] == (1, 2)
