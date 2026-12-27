class Op:

    @staticmethod
    def index(x):
        if isinstance(x, int):
            return x
        raise TypeError("not an int")

    @staticmethod
    def add(x, y):
        return x + len(y)

    @classmethod
    def next(cls, x):
        return x + 1


def wrap(axis):
    return [Op.index(axis)]


assert Op.index(0) == 0
assert wrap(3) == [3]
assert Op().add(1, "ab") == 3
assert Op.add(2, "a") == 3
assert Op.next(0) == 1
assert Op().next(2) == 3
