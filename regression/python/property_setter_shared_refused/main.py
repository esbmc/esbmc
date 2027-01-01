class Tank:

    def __init__(self) -> None:
        self._level = 0

    @property
    def level(self) -> int:
        return self._level

    @level.setter
    def level(self, value: int) -> None:
        self._level = min(value, 10)


class Gauge:

    def __init__(self) -> None:
        self.level = 1


gauge = Gauge()
gauge.level = 25
assert gauge.level == 25
