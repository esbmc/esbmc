class Team:

    def last(self, names: list[str]) -> str:
        return max(names)

    def total(self) -> float:
        scores = [1.5, 2.0]
        return sum(scores)

    def first(self, names: list[str]) -> str:
        return min(names, default="none")


team = Team()
assert team.last(["bob", "al"]) == "bob"
assert team.total() == 3.5
assert team.first([]) == "none"
