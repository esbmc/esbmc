def done(i: int) -> bool:
    return i >= 3


i: int = 0
while not done(i):
    i += 1
assert i == 3
