# A character chosen by a conditional expression beside a longer str keeps
# its text.
def pick(b: bool) -> None:
    s = "abc"
    x = s[0] if b else "ab"
    assert x != "a"


pick(True)
