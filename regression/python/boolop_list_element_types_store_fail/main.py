rows = [[1], [2]]
table = rows or [[3]]
table[0][0] = 9
assert rows[0][0] == 1
