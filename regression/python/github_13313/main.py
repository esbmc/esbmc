c = 0


def nx() -> int:
    global c
    c += 1
    return c


n = 0
for i in range(nx() + 2):
    n += 1
    if n == 5:
        break
assert n == 3
assert c == 1

order = 0


def first() -> int:
    global order
    assert order == 0
    order = 1
    return 1


def second() -> int:
    global order
    assert order == 1
    order = 2
    return 4


total = 0
for j in range(first(), second()):
    total += j
assert total == 6
assert order == 2

steps = 0


def two() -> int:
    global steps
    steps += 1
    return 2


m = 0
for k in range(0, 6, two()):
    m += k
assert m == 6
assert steps == 1


def loop_in_function() -> int:
    count = 0
    for _ in range(nx()):
        count += 1
    return count


assert loop_in_function() == 2
assert c == 2
