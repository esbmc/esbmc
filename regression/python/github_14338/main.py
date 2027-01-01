def squares(n):
    while True:
        yield n * n
        n += 1


gen = squares(2)
for i in range(3):
    try:
        a += next(gen)
    except NameError:
        a = next(gen)
assert a == 29
