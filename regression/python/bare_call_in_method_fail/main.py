class Box:

    @staticmethod
    def area(width: int) -> int:
        return width

    def double(self) -> int:
        return 2 * area(3)


assert Box().double() == 6
