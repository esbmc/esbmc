/* esbmc/esbmc#14759: the run from the value the loop is entered with violates
   the claim, so the violation is the program's own (#11027). */
int main(void)
{
  int x = 0;
  int idx;
  __ESBMC_loop_invariant(x == 0);
  for (idx = 3; idx < 10; ++idx)
  {
    __ESBMC_assert(x == 1, "x is 1");
  }
  return 0;
}
