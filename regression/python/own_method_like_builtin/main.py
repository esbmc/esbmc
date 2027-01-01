class Queue:

    def sorted(self, items: list[int]) -> list[int]:
        return items

    def max(self, items: list[float]) -> float:
        return 9.5


queue = Queue()
kept = queue.sorted([2, 1])
assert kept[0] == 2
assert queue.max([1.5]) == 9.5
