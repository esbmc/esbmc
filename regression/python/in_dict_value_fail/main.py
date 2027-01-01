def adjacent(graph: dict[int, list[int]], a: int, b: int) -> bool:
    return b in graph[a]


assert adjacent({0: [1], 1: [0, 2]}, 1, 2)
assert adjacent({0: [1], 1: [0, 2]}, 0, 2)
