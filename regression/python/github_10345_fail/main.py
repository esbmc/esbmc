import random


def my_sum(a, b, *rest):
    result = a + b
    for x in rest:
        result += x
    return result


n = random.randint(0, 3)
extra = [random.randint(0, 9) for _ in range(n)]
assert my_sum(1, 2, *extra) == 4 + sum(extra)
