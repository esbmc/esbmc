count = 0
for number in (n for n in [1, 2, 3] if n > 1):
    count = count + 1
assert count != 2
