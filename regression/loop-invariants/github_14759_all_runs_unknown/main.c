/* esbmc/esbmc#14759 without a violation in the program: "s is 3" fails only
   against the weak invariant, so the run stays UNKNOWN. */
int nondet_int(void);
int main(void)
{
  int i = 0, s = 0;
  int x = nondet_int();
  if (x == 5)
    return 0;
  __ESBMC_assert(x != 5, "x is not 5");
  __ESBMC_loop_invariant(i >= 0);
  while (i < 3)
  {
    s++;
    i++;
  }
  __ESBMC_assert(s == 3, "s is 3");
  return 0;
}
