# A str variable holding one character still concatenates.
word = "xy"
t: str = word[0]
t += "b"
assert t != "xb"
