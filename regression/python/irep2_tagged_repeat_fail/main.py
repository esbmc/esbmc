def pick(c: bool):
    if c:
        return 1
    return "a"


x = pick(False)
repeated = True
try:
    x * 2
except TypeError:
    repeated = False
assert repeated
