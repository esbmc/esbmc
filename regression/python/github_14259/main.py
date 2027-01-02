ages = {"ann": 1, "bo": 2}
pairs = list(ages.items())
assert len(pairs) == 2
assert pairs[0][1] == 1
assert pairs[1][0] == "bo" and pairs[1][1] == 2

squares = {1: 10, 2: 20}
listed = list(squares.items())
listed.append((3, 30))
assert listed[1][0] == 2 and listed[2][1] == 30

held = tuple(ages.items())
assert held[1][1] == 2

for number, square in list(squares.items()):
    if square == 10:
        del squares[number]
assert len(squares) == 1 and 2 in squares
