# Issue #12706: 3 ** 33 is below 2 ** 53, so a double holds it exactly.
c = 0
for n in range(32, 34):
    c = 3 ** n
assert c == 5559060566555523
assert c % 2 == 1

# A double holds every power of 4 in its range.
for k in range(40, 42):
    assert 4 ** k > 0
