# #13731: sort() and sorted() order tuples item by item, breaking a first-item tie by the second.
scores = [(1, 3), (0, 9), (1, 2)]
scores.sort()
assert scores[0] == (0, 9)
assert scores[1] == (1, 2)
assert scores[2] == (1, 3)

scores.append((0, 1))
ranked = sorted(scores, reverse=True)
assert ranked[0] == (1, 3)
assert ranked[1] == (1, 2)
assert ranked[3] == (0, 1)
