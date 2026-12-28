class Picker:
    def pick(self, x: int | None = 7, y: int = 0) -> int:
        if x is None:
            return y
        return x + y
