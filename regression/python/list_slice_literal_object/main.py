# --no-slice keeps every step, so a call left as a value reaches the solver.
class Car:
    def __init__(self, speed: int) -> None:
        self.speed = speed


cars = [Car(2), Car(1)]
b = cars[0:2]
assert b[0].speed == 2
assert b[1].speed == 1
