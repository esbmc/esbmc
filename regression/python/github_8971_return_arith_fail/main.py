def run(c):
    if c:
        v = 1
    else:
        v = "a"
    return v + v


assert run(True) == 1
assert run(False) == "aa"
