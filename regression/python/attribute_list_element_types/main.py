# The element types of a list in one attribute say nothing about another list.
class Log:

    def __init__(self, n: int):
        self.times = [2.5, 1.5]
        self.codes = [n, 4]
        self.words = ["a", "c"]

    def time(self, i: int) -> float:
        return self.times[i]


class Timed(Log):

    def __init__(self, n: int):
        super().__init__(n)
        self.ids = [n, n]


class Names:

    def __init__(self):
        self.times = ["noon", "night"]


i: int = nondet_int()
log = Log(3)
timed = Timed(5)
names = Names()
if 0 <= i < 2:
    assert log.times[i] > 1.0
    assert log.time(i) < 3.0
    assert log.codes[i] >= 3
    assert timed.times[i] + 0.5 >= 2.0
assert names.times[1] == "night"
assert log.words[1] == "c"
