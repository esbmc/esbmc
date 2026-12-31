# #13414: a comprehension inside a for loop's iterable runs once, before the loop.
for a, b in zip([1], [x for x in [2]]):
    assert b == 3
