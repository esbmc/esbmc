# Copying a list keeps an int past 64 bits whole.
import random

a = random.randint(2**70, 2**71)
b = a + 0

joined = [1] + [a]
assert b in joined

extended = [1]
extended.extend([a])
assert extended[1] == b

s = {1}
s.add(a)
assert b in s

# A 7-character str is as wide as an int but is not one.
words = ["abcdefg", "x"]
copied = words.copy()
assert copied[0][2] == "c"
