rows = [[1], [2]]
table = rows or [[3]]
assert table[0][0] == 1
table[0][0] = 9
assert rows[0][0] == 9
table[1].append(5)
assert len(rows[1]) == 2

pairs = [(1, 2)]
chosen = pairs or [(3, 4)]
assert chosen[0][1] == 2

words = ["ab"]
other = words and ["cde"]
assert other[0][1] == "d" and len(other[0]) == 3

first = [[1]]
last = first or rows or [[4]]
assert last[0][0] == 1
