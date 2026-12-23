from m import *

use_first = func1() == 42
f = func1 if use_first else func2()
c = f()
assert c == 42
