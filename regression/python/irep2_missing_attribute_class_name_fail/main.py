class Sensor:
    def __init__(self, ready: bool) -> None:
        if ready:
            self.level = 1


s = Sensor(False)
try:
    s.level
except AttributeError as e:
    # The message names the class: 'Sensor' object has no attribute 'level'.
    assert str(e) == "'' object has no attribute 'level'"
