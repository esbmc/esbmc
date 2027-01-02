# #13081: a name a module imports from another is read through that module.
import again

assert again.f(-3) == 8
