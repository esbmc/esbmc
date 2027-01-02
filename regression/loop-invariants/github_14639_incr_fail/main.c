/* #14639: two iterations of the first loop take the path around the annotated
   one and violate the claim, which at k = 1 only the abstraction violates. */
_Bool nondet_bool(void);
int main(void)
{
  int i = 0, j = 0, s = 0;
  while (j < 2 && nondet_bool())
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
  return 0;
}
