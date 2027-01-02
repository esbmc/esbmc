def pick(c: bool):
    if c:
        return 1
    return "a"


x = pick(True)
y = pick(True)
repeated = True
try:
    assert x * y * 2 == 2
except TypeError:
    repeated = False
assert repeated
