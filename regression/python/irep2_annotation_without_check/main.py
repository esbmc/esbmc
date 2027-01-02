from typing import Any

x: Any = 2.5
y: "Missing" = 3
assert x == 2.5 and y == 3
