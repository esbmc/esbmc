class Op:

    @staticmethod
    def add(x, y):
        return x + len(y)


assert Op().add(1, "ab") != 3
