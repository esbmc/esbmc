class Gauge:

    def __init__(self) -> None:
        self.level = 0

    def fill(self, top: int) -> int:
        for self.level in range(1, top):
            pass
        return self.level


gauge = Gauge()
assert gauge.fill(4) == 3
for gauge.level, step in zip([7, 8], [1, 2]):
    assert gauge.level == step + 6

slots = [0, 0]
for slots[0], slots[1] in [(1, 2), (3, 4)]:
    pass
assert slots == [3, 4]
