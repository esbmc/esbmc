# #13288: a call to a method defined later keeps its value as an argument.
class C:

    def run(self) -> int:
        return self.later(self.t())

    def later(self, a: int) -> int:
        return a

    def t(self) -> int:
        return 2


assert C().run() == 3
