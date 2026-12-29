import heapq

heap = [3, 1, 2]
heapq.heapify(heap)

i = 0
while i < 3:
    i += 1

assert heap[0] == 1
assert [i, heap[0]] == [3, 1]
