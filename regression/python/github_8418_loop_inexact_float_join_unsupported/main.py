a = 1
i = 0
while i < 2:
    r = a
    if i == 1:
        a = 2.5
    i = i + 1

assert a == 2.5
assert r == 1
assert i == 2
