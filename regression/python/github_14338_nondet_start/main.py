import random


def squares(n):
    while True:
        yield n**2
        n += 1


start = random.randint(-10, 10)
gen = squares(start)
for i in range(5):
    try:
        a += next(gen)
    except NameError:
        a = next(gen)
assert a == sum((start + k)**2 for k in range(5))
assert a >= 0
