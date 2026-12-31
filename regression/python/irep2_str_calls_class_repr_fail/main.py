class Lamp:
    def __init__(self) -> None:
        self.on = True

    def __repr__(self) -> str:
        return "lamp"


lamp = Lamp()
assert str(lamp) == "lamp"
assert str(lamp) == "bulb"
