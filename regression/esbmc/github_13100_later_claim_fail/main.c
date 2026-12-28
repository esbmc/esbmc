/* The NULL check violated at k = 2 leaves the forward condition and the
   inductive step; "deep" fails at k = 5 on a path that never dereferences
   NULL and must still be found (#13100). */
_Bool nondet_bool(void);

int main(void)
{
  int x = 1, i = 0;
  while (nondet_bool())
  {
    i++;
    int *p = (i == 2 && nondet_bool()) ? 0 : &x;
    __ESBMC_assert(*p == 0, "own");
    if (i == 5)
      __ESBMC_assert(0, "deep");
  }
  return 0;
}
