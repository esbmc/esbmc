def words():
    ws = ["ab", "c"]
    return ws


xs = list(words())
ys = list(xs)
ys.append("def")
assert len(xs) == 2
assert len(xs[0]) == 2
assert len(words()[1]) == 1
