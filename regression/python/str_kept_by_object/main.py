from dataclasses import dataclass


@dataclass
class Point:
    label: str


class Person:

    def __init__(self, name: str) -> None:
        self.name = name

    def rename(self, name: str) -> None:
        self.name = name


name = "abc"
other = "xyz"
point = Point(name)
person = Person(name)
name = other
assert point.label == "abc"
assert person.name == "abc"
person.rename(other)
other = "abc"
assert person.name == "xyz"
