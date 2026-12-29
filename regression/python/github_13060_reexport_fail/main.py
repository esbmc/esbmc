# A module that re-exports a def named like a builtin does not hold the builtin (#13060).
import again

assert again.abs(-3) == 3
