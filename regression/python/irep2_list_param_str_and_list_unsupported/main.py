def pick(row):
    return row[2][0] + row[1]


assert pick(["a", 1, [2]]) == 3
