def add_greeting(cls):
    class NewClass(cls):
        def greet(self):
            return "hello"
    return NewClass


@add_greeting
class Base:
    def greet(self):
        return 42


assert Base().greet() == "hello"
