import heapq

h: list[int] = []
heapq.heappush(h, 1)
assert h[0] == 2
