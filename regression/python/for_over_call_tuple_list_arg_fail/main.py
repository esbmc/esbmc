def play(move):
    (cell, value) = move
    return cell + value


def find_moves(n):
    return [(i, 10) for i in range(n)]


total = 0
for move in find_moves(3):
    total += play(move)
assert total == 30
