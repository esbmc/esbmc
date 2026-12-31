class Title:
    def __init__(self) -> None:
        self.size = 3

    def count(self, step: int) -> int:
        return self.size + step


class Page:
    def __init__(self) -> None:
        self.title = Title()


page = Page()
assert page.title.count(1) == 4
