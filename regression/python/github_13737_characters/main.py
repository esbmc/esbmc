assert "5".isdigit() and not "5a".isdigit()
assert not "\u00e9".isdigit() and "\u00e9".isalpha() and "\u00e91".isalnum()
assert "\u00c9".isupper() and not "\u00c9".islower()
assert "\u00e9".islower() and not "\u00e9".isupper()
