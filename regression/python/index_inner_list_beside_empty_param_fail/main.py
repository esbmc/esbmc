def first(rows):
    return rows[0][0]


assert first([[7], []]) == 7
assert first([[7, 8], [], [9]]) == 8
