def pick(c: bool):
    if c:
        return 1
    return "a"


x = pick(False)
y = pick(True)
repeated = True
try:
    x * y
except TypeError:
    repeated = False
assert repeated
