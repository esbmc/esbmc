# The str passed has another length at each pass of the loop.
def size(x: str) -> int:
    return len(x)


s = "a"
total = 0
for i in range(3):
    total += size(s)
    s = s + "b"
assert total == 3
