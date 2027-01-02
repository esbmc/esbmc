def pick(c: bool):
    if c:
        return -0.0
    return "a"


x = pick(True)
caught = False
try:
    1 / x
except ZeroDivisionError:
    caught = True
assert not caught
