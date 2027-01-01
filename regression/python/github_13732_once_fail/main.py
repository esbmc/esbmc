log: list[int] = []


def number(value: int) -> int:
    log.append(value)
    return value


items = [5, 6]
items[number(1)] += 10
assert len(log) != 1
