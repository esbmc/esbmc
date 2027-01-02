/* #14639: both assertions fail in the program, which the weak invariant hides.
   The inductive step may not prove the second by assuming the first. */
_Bool nondet_bool(void);
int main(void)
{
  int i = 0, n = 0, s = 0;
  __ESBMC_loop_invariant(1);
  while (i < 3)
  {
    s++;
    i++;
  }
  while (nondet_bool())
  {
    __ESBMC_assert(s != 3, "s is not 3");
    if (n >= 4)
      __ESBMC_assert(s != 3, "s is not 3 later");
    n++;
  }
  return 0;
}
