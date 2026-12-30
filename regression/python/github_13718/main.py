calls = 0


def seen(value: int) -> int:
    global calls
    calls += 1
    return value


def total(limit: int) -> int:
    result = 0
    for number in (n + 1 for n in range(limit)):
        if number == 2:
            continue
        result = result * 10 + number
    return result


count = 0
for number in (n for n in [1, 2, 3] if n > 1):
    count = count + 1
assert count == 2
assert total(3) == 13

n = 9
for item in (seen(n) for n in [5, 6, 7]):
    if item == 6:
        break
assert calls == 2 and n == 9

pairs = 0
for a, b in ((i, i + 1) for i in range(3) if i != 1):
    pairs = pairs * 100 + a * 10 + b
else:
    pairs = pairs + 1000
assert pairs == 1123
