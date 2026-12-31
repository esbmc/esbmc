def pick(row):
    return row[1][1] + row[0]


assert pick([1, ["a", 6]]) == 7
