# pick() returns f (str) or g (int); the call of its result is tagged (#9068).
from mod import pick

b = pick(True)()
assert b == "a"
