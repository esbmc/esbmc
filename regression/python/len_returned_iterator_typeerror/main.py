def backwards():
    return reversed([1, 2])


def evens(n: int):
    return (x for x in range(n) if x % 2 == 0)


def count_up():
    yield 1


errors = 0
try:
    len(backwards())
except TypeError:
    errors += 1
held = evens(4)
try:
    len(held)
except TypeError:
    errors += 1
try:
    len(count_up())
except TypeError:
    errors += 1
assert errors == 3
assert list(backwards()) == [2, 1]
