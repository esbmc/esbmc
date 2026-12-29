class Box:
    def __init__(self, size: int):
        self.size = size

    def get(self, key: str) -> int:
        return self.size


sizes = {"a": 1, "b": 2}
box = Box(5)
assert sizes.get("b") + box.get("b") == 7
