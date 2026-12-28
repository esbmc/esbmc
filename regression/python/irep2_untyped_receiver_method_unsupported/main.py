from typing import Any


class Tag:
    def startswith(self, p: str) -> bool:
        return False


def f(x: Any) -> bool:
    return x.startswith("a")


assert not f(Tag())
