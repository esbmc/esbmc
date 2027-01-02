class Queue:

    def sorted(self, items: list[int]) -> list[int]:
        return items


kept = Queue().sorted([2, 1])
assert kept[0] == 1
