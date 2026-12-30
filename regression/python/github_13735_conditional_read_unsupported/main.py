numbers = (x for x in [1, 2])
flag = nondet_bool()
seen = 0
if flag and sum(y for y in numbers) == 3:
    seen = 1
assert sum(numbers) == (0 if flag else 3)
