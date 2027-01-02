def run(c):
    if c:
        v = 1
    else:
        v = "a"
    return v + v


assert run(True) == 2
assert run(False) == "aa"
