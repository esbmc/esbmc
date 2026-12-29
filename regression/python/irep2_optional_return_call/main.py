# The result of a method call is wrapped when the caller returns an Optional.
class Box:
    def __init__(self, v: int):
        self.v = v

    def get(self) -> int:
        return self.v

    def maybe(self, flag: bool) -> int | None:
        if flag:
            return self.get()
        return None


assert Box(7).maybe(True) == 7
assert Box(7).maybe(False) is None
