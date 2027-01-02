/* esbmc/esbmc#14639 with an invariant that decides the claim. */
_Bool nondet_bool(void);

int main(void)
{
  int i = 0, j = 0, s = 0;
  while (j < 4 && nondet_bool())
    j++;
  if (j < 2)
  {
    __ESBMC_loop_invariant(i >= 0 && i <= 3 && s == i);
    while (i < 3)
    {
      s++;
      i++;
    }
  }
  else
    s = 3;
  __ESBMC_assert(s == 3, "s is 3");
  __ESBMC_assert(j < 2 || s > 2, "s is above 2 from j = 2 on");
  return 0;
}
