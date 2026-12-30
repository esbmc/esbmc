def total(xs: list[int]) -> int:
    doubled = (2 * x for x in xs)
    xs.append(3)
    return sum(doubled)


numbers = [1]
generator = (n for n in numbers)
numbers.append(5)
assert len(list(generator)) == 2

assert total([1, 2]) == 12

# The source and range() arguments are those at creation; other names are read late.
size = 2
offset = 1
shifted = (i + offset for i in range(size))
size = 5
offset = 10
assert sum(shifted) == 21

# A loop sees what its own body appends.
items = [1, 2]
seen = 0
later = (x for x in items)
for item in later:
    seen += item
    if item == 1:
        items.append(4)
assert seen == 7
