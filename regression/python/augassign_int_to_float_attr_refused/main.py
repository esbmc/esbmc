# The attribute's field is an int, so storing 0.5 would keep 0.
class Account:

    def __init__(self) -> None:
        self.total = 0

    def add(self, amount: float) -> None:
        self.total += amount


a = Account()
a.add(0.5)
assert a.total == 0.5
