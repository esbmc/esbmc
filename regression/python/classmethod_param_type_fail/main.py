class Op:

    @classmethod
    def next(cls, x):
        return x + 1


assert Op.next(0) != 1
