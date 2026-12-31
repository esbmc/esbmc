class Op:

    @staticmethod
    def next(x):
        return x + 1


assert Op.next(0) != 1
