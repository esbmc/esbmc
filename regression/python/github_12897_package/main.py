# The modules of a package rebind their own names.
from pkg.absolute import after, before
from pkg.relative import after as last

assert (before, after, last) == (1, 2, 3)
