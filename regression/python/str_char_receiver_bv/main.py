for c in "aB1 ":
    if c == "a":
        assert c.isalpha()
        assert c.isascii()
        assert c.islower()
        assert not c.isdigit()
        assert not c.isspace()
        assert c.upper().isalpha()
    if c == "B":
        assert not c.islower()
        assert c.lower().islower()
    if c == "1":
        assert c.isdigit()
        assert not c.isalpha()
    if c == " ":
        assert c.isspace()
