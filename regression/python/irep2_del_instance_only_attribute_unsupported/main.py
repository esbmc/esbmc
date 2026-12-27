class Gauge:
    def __init__(self) -> None:
        self.limit = 2


g = Gauge()
del g.limit
