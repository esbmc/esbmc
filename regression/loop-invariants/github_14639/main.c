/* #14639: the stronger invariant proves what github_14639_fail violates. */
_Bool nondet_bool(void);
int main(void)
{
  int i = 0, j = 0, s = 0;
  while (j < 2 && nondet_bool())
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
  return 0;
}
