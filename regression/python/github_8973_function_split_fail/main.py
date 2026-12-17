def run(c, n):
    if c:
        v = n
    else:
        v = float(n)
    return v + 1


assert isinstance(run(False, 2), int)
