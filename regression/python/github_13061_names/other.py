from a import b as inner


def change() -> None:
    inner.x = 7
