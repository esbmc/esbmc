def run(c, n):
    if c:
        v = n
    else:
        v = float(n)
    return v + 1


assert run(True, 2) == 3
assert run(False, 2) == 3.0
