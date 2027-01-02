class Key:

    def __init__(self, n: int) -> None:
        self.n = n


keys = [Key(1), Key(2)]
least = min(keys)
assert len(keys) == 2
