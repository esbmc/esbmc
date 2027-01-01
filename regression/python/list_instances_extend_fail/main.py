# A list holds references to instances, whatever the size of the class.
class Car:
    def __init__(self, brand: str, speed: int) -> None:
        self.brand = brand
        self.speed = speed


cars = [Car("T", 1), Car("H", 2)]
b = []
b.extend(cars)
assert b == cars
assert b[1].speed == 3
