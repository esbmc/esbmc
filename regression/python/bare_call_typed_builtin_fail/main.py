class Team:

    def last(self, names: list[str]) -> str:
        return max(names)


assert Team().last(["bob", "al"]) == "al"
