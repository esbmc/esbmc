/* esbmc/esbmc#14639 with --keep-verified-claims: neither the violation settled
   at k = 1 nor the claim the invariant leaves open keeps the forward condition
   from proving the last claim. */
_Bool nondet_bool(void);

int main(void)
{
  int i = 0, s = 0, k = 0;
  __ESBMC_assert(!nondet_bool(), "never true");
  if (nondet_bool())
  {
    __ESBMC_loop_invariant(i >= 0);
    while (i < 3)
    {
      s++;
      i++;
    }
    __ESBMC_assert(s == 3, "s is 3");
  }
  while (k < 3)
    k++;
  __ESBMC_assert(k == 3, "k is 3");
  return 0;
}
