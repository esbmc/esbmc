class Tank:

    def __init__(self) -> None:
        self._level = 0

    @property
    def level(self) -> int:
        return self._level

    @level.setter
    def level(self, value: int) -> None:
        self._level = min(value, 10)


class Fixed(Tank):
    level = 5


fixed = Fixed()
fixed.level = 25
assert fixed.level == 25
