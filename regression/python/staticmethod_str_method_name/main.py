class K:
    @staticmethod
    def index(x: int) -> int:
        return x + 1

    @staticmethod
    def count(x: int) -> int:
        return x * 2


assert K.index(1) == 2
assert K.count(3) == 6
