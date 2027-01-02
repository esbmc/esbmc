/* esbmc/esbmc#14639: at k = 1 "s is 3" fails only against the weak invariant.
   From k = 3 on, two iterations of the first loop avoid the second loop, and
   the claim is violated. */
_Bool nondet_bool(void);

int main(void)
{
  int i = 0, j = 0, s = 0;
  while (nondet_bool())
    j++;
  if (j < 2)
  {
    __ESBMC_loop_invariant(i >= 0);
    while (i < 3)
    {
      s++;
      i++;
    }
  }
  else
    s = 7;
  __ESBMC_assert(s == 3, "s is 3");
  __ESBMC_assert(j < 2 || s == 7, "s is 7 from j = 2 on");
  return 0;
}
