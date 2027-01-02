class Person:

    def __init__(self, name: str) -> None:
        self.name = name

    def rename(self, name: str) -> None:
        self.name = name


name = "abc"
other = "xyz"
person = Person(name)
name = other
assert person.name == "xyz"
