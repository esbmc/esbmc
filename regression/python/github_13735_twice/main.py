def count(consume: bool) -> int:
    iterator = reversed([1, 2])
    if consume:
        first = list(iterator)
    return len(list(iterator))


iterator = reversed([1, 2])
first = list(iterator)
second = list(iterator)
assert first == [2, 1]
assert len(second) == 0

assert count(True) == 0
assert count(False) == 2

names = (str(x) for x in [1, 2])
joined = ",".join(names)
again = ",".join(names)
assert joined == "1,2"
assert again == ""

numbers = (x for x in [1, 2])
passes = 0
for _ in range(2):
    for number in numbers:
        passes += 1
assert passes == 2
