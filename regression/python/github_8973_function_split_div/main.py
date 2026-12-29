def run(c, n):
    if c:
        v = n
    else:
        v = n / 2
    return v


assert run(True, 2) == 2
assert run(False, 3) == 1.5
