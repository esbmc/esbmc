assert "a".center(4, "é") == "éaéé"
assert "ab".ljust(4, "é") == "abéé"
assert "ab".rjust(3, "€") == "€ab"
assert len("a".center(3, "é")) == 3
