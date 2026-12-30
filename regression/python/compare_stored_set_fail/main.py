class Box:

    def __init__(self) -> None:
        self.items: set = {1, 2}


assert Box().items != {1, 2}
