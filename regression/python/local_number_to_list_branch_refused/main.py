def pick(c: bool):
    x = 5
    if c:
        x = [1, 2]
    return x


assert pick(True) == [1, 2]
