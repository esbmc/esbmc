# Issue #12706: the check runs where an and/or operand is evaluated.
ok = True
for n in range(34, 35):
    ok = n > 0 and 3 ** n % 2 == 0
assert ok
