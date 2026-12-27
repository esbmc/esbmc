from typing import Any


def pick(c: bool) -> Any:
    if c:
        return 10
    return "ten"


def main() -> None:
    # The Any return of an int or a str is a tagged value, so binding it to
    # a variable keeps the str (#13476).
    v = pick(False)
    assert v == "ten"


main()
