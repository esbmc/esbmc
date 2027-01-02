def adjacent(graph: dict[int, list[int]], a: int, b: int) -> bool:
    return b in graph[a]


groups = {"odd": {1, 3}, "even": {2, 4}}
factors = {6: [2, 3], 5: [5]}

assert adjacent({0: [1], 1: [0, 2]}, 1, 2)
assert not adjacent({0: [1], 1: [0, 2]}, 0, 2)
assert 3 in groups["odd"]
assert 3 not in groups["even"]
for number in factors:
    assert 1 not in factors[number]
factors[5].append(1)
assert 1 in factors[5]
