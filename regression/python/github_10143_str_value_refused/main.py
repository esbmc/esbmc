# #10143: g() is "", so g() and True is "", which a tagged result reads as false.
def g() -> str:
    return ""


z = g() and True
assert not z
