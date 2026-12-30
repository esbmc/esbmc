# The first iterable is the object the generator was created with, whatever
# rebinds its name before or while the generator is read.
size = 2


def grow() -> None:
    global size
    size = 5


def square(x: int) -> int:
    return x * x


indices = (i for i in range(size))
grow()
assert sum(indices) == 1

bound = 2
rounds = 0
steps = (i for i in range(bound))
for step in steps:
    rounds += 1
    bound = 5
assert rounds == 2

left = [1, 2]
right = [3, 4]
products = (a * b for a, b in zip(left, right))
left.append(9)
assert sum(products) == 11

values = [1, 2]
base = (v for v in values)
doubled = (2 * v for v in base)
values.append(3)
assert [d + 1 for d in doubled] == [3, 5, 7]

items = [1, 2]
backwards = reversed(items)
items.append(3)
total = 0
for item in backwards:
    total += square(item)
assert total == 5

nested = [1]
if size == 5:
    later = (n for n in nested)
    if total == 5:
        nested.append(4)
        assert sum(later) == 5
