rows = [[1], [2]]
table = rows or [[3]]
assert table[0][0] == 3
