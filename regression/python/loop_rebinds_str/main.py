s = "abc"
n = 0
for c in s:
    s = "x"
    n += 1
assert n == 3
