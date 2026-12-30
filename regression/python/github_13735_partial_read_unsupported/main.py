numbers = (x for x in [1, 2])
total = 0
for number in numbers:
    if number == 1:
        break
for number in numbers:
    total += number
assert total == 2
