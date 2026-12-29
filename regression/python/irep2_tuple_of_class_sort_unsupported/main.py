class Key:
    def __init__(self, k: int):
        self.k: int = k

    def __lt__(self, other: "Key") -> bool:
        return self.k > other.k


pairs = [(Key(1), 1), (Key(2), 2)]
pairs.sort()
assert pairs[0][1] == 2
