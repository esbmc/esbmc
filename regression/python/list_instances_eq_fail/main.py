# A list holds references to instances, whatever the size of the class.
class Car:
    def __init__(self, brand: str, speed: int) -> None:
        self.brand = brand
        self.speed = speed


cars = [Car("T", 1), Car("H", 2)]
b = sorted(cars, key=lambda c: c.speed)
assert b == cars
b[0] = cars[1]
assert b == cars
