ages = {"ann": 4}
empty: dict[str, int] = {}
count = 1

if not (ages and count > 0):
    count = 5
assert count == 1

assert bool(ages and count > 0)
assert not bool(empty or count > 3)

if (empty and count > 0) or count == 1:
    count = 7
assert count == 7

while not (empty or count > 8):
    count += 1
assert count == 9

assert (2 if not (ages and count > 0) else 3) == 3
