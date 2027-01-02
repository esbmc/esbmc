class Box:

    def __init__(self, xs: list[int]) -> None:
        self.xs = xs

    def len(self) -> int:
        return len(self.xs)

    def print(self, mark: int) -> int:
        print(self.xs)
        return mark

    def input(self) -> int:
        return self.xs[0]

    def isinstance(self, n: int) -> bool:
        return self.xs[1] == n

    def any(self, n: int) -> bool:
        return n in self.xs


class Crate(Box):

    def size(self) -> int:
        return self.len()


crate = Crate([4, 5])
assert crate.print(7) == 7
assert crate.input() == 4
assert crate.isinstance(5) and not crate.isinstance(4)
assert crate.any(5) and not crate.any(6)
assert crate.size() == 2
assert Box([1, 2]).len() == 2
