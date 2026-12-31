class Reader:

    def __init__(self, options: dict[str, int]) -> None:
        self.size = options["size"]


assert Reader({"size": 3}).size == 4
