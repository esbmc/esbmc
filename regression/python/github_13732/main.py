log: list[int] = []


def number(value: int) -> int:
    log.append(value)
    return value


items = [5, 6]
items[number(1)] += 10
assert len(log) == 1 and items[1] == 16

grid = [[1, 2], [3, 4]]
grid[number(1)][number(0)] += 5
assert len(log) == 3 and log[1] == 1 and log[2] == 0
assert grid[1][0] == 8

table: dict[int, int] = {}
table[number(3)] = number(4)
assert log[3] == 4 and log[4] == 3
assert table[3] == 4
