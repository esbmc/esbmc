plugins = 0
last = 0


class Plugin:

    def __init_subclass__(cls, priority: int = 1) -> None:
        global plugins, last
        super().__init_subclass__()
        plugins += 1
        last = priority


assert plugins == 0


class First(Plugin):
    pass


assert plugins == 1 and last == 1


class Second(First, priority=5):
    pass


assert plugins == 2 and last == 5
