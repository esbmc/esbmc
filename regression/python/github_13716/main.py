counter = [2]
queue = [1]
table = [10, 20]
grid = [[1, 2], [3, 4]]


def read() -> int:
    return counter[0]


def write(value: int) -> None:
    counter[0] = value


def total() -> int:
    result = 0
    for number in queue:
        result += number
    return result + table[1]


write(7)
assert read() == 7 and counter[0] == 7

queue += [8]
assert queue[-1] == 8 and total() == 29

grid[0][1] = 9
rows = 0
for row in grid:
    rows += row[1]
assert rows == 13

held = [table, table]
held[0][1] = 5
assert table[1] == 5

first = [1, 2]
either = first or [3]
either[0] = 8
assert first[0] == 8

second = [3, 4]
chosen = first if len(queue) == 1 else second
chosen[1] = 6
assert second[1] == 6
