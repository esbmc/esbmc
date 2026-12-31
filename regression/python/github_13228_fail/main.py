# #13228: a walrus in a str passed to len() runs once.
def f(s: str) -> int:
    return len(s + (s := "xyz"))


assert f("ab") == 6
