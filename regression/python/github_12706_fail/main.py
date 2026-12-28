# Issue #12706: 3 ** 34 is 16677181699666569, an odd number.
c = 0
for n in range(34, 35):
    c = 3 ** n
assert c % 2 == 0
