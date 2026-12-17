# The value is "" or a bool; a bool cast to a str pointer is not modelled,
# and the empty str would read as true (#10130).
def f(t: str):
    return t and t[0] == "a"


assert not f("")
