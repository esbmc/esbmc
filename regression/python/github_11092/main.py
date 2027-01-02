# ord() of a string's character is a Python int, so sum() and list equality
# read it at the int's width (#11092).
def upper_sum(s: str) -> int:
    return sum(ord(c) for c in s if c.isupper())


codes = [ord(c) for c in "aB"]
assert codes == [97, 66]
assert upper_sum("aBC") == 133
