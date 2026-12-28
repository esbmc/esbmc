def inner_len(rows, i):
    return len(rows[i])


assert inner_len([[1], []], 1) == 0
assert inner_len([[], [1, 2]], 0) == 0
assert inner_len([[1, 2], []], 0) == 2
