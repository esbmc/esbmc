def pick(row):
    return row[1][1][0] + row[0]


assert pick([1, [[2.5, 3.5], [4.5, 5.5]]]) == 3.5
