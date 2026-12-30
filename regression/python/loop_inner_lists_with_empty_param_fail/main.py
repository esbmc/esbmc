def total_len(rows):
    n = 0
    for row in rows:
        n += len(row)
    return n


assert total_len([["a"], [], ["b", "c"]]) == 1
