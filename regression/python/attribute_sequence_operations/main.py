class Log:

    def __init__(self, n: int):
        self.words: list[str] = ["b", "a"]
        self.times: list[float] = [2.5, 1.5]
        self.codes = [n, 4]
        self.pair = (n, 4)

    def twice(self):
        return self.codes * 2

    def both(self):
        return 2 * self.pair

    def line(self) -> str:
        return "-".join(self.words)


log = Log(3)
assert log.twice() == [3, 4, 3, 4]
assert log.both()[2] == 3
assert log.line() == "b-a"
assert sum(log.times) == 4.0
assert min(log.times) == 1.5
assert max(log.words) == "b"
