def last(values: list[int]) -> int:
    return values.pop()


c = True
xs = [1, [2], "ab"]
if c:
    xs.pop(0)
assert xs[0] == [2] and xs[1] == "ab"
xs.reverse()
assert xs[0] == "ab" and xs[1] == [2]
word, inner = xs
assert word == "ab" and inner == [2]

rows = [[1], ["ab"], [3]]
assert rows[1][0] == "ab"
assert rows.pop()[0] == 3
assert rows[0][0] == 1

numbers = [1, 2.5]
if c:
    numbers.reverse()
assert numbers[0] == 2.5 and numbers[1] == 1
assert last([1, 2]) == 2
