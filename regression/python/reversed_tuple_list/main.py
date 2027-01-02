def play(move):
    (cell, value) = move
    return cell + value


xs = [(1, 2), (3, 4), (5, 6)]
ys = list(reversed(xs))
xs.append((7, 8))
assert len(ys) == 3
(a, b) = ys[2]
assert a == 1 and b == 2
assert play(ys[0]) == 11

moves: list[tuple[int, int]] = list(reversed([(1, 0), (0, 5)]))
(c, d) = moves[0]
assert c == 0 and d == 5
