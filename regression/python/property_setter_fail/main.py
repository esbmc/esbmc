class Tank:

    def __init__(self, level: int) -> None:
        self._level = 0
        self._resets = 0
        self.level = level

    @property
    def level(self) -> int:
        return self._level

    @level.setter
    def level(self, value: int) -> None:
        self._level = min(value, 10)

    @level.deleter
    def level(self) -> None:
        self._level = 0
        self._resets += 1


class Deep(Tank):
    pass


tank = Tank(4)
assert tank.level == 4
tank.level = 25
assert tank.level == 10
tank.level -= 3
assert tank.level == 7
del tank.level
assert tank.level == 0 and tank._resets == 1
deep = Deep(3)
deep.level = 50
assert deep.level == 50
