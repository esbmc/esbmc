log: list[int] = []


def number(value: int) -> int:
    log.append(value)
    return value


table: dict[int, int] = {}
table[number(1)] = number(2)
assert log[0] == 1
