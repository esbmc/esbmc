def play(move):
    (cell, value) = move
    return cell + value


xs = [(1, 2), (3, 4), (5, 6)]
ys = list(reversed(xs))
assert play(ys[0]) == 3
