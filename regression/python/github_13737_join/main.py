import os
import os.path

assert os.path.join("a", "b", "c") == "a/b/c"
assert os.path.join("a", "/b", "c") == "/b/c"
assert os.path.join("a", "b", "c", "/d") == "/d"
assert os.path.join("a", "b") == "a/b"
