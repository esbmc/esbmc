# #13414: a comprehension inside a for loop's iterable runs once, before the loop.
for a, b in zip([1], [x for x in [2]]):
    assert b == 2

total = 0
for i in range(0, len([x for x in [5, 6, 7]])):
    total += i
assert total == 3

for v in sorted([x * 2 for x in [3, 1]]):
    assert v >= 2
