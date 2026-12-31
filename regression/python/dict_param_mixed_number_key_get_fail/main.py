def read(d: dict) -> int:
    return d.get(True, 0)


assert read({1: 5}) == 0
