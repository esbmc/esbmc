class P:
    def __init__(self, x):
        self.x = x


def first():
    d = [P(i) for i in range(2)]
    return d[0]


assert first().x == 0
