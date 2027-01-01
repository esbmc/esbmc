class Log:

    def __init__(self, n: int):
        self.times = [2.5, 1.5]
        self.codes = [n, 4]


log = Log(3)
assert log.times[0] > 2.0
assert log.times[1] > 100.0
