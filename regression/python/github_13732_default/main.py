log: list[int] = []


def number(value: int) -> int:
    log.append(value)
    return value


table = {5: 4}
assert table.get(number(5), number(1)) == 4
assert log == [5, 1]
assert table.get(6, number(2)) == 2
assert table.pop(5, number(3)) == 4
assert log == [5, 1, 2, 3]
assert table.setdefault(7, number(4)) == 4
assert log == [5, 1, 2, 3, 4]
