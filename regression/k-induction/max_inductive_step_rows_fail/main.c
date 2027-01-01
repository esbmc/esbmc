/* A violated claim and an unproved one next to "x is 0", which is inductive.
   "y is not 4" fails past --max-inductive-step, at k = 5. */
int nondet_int(void);

int main(void)
{
  int x = 0;
  unsigned y = 0;
  while (nondet_int())
  {
    __ESBMC_assert(x == 0, "x is 0");
    __ESBMC_assert(y != 4, "y is not 4");
    __ESBMC_assert(y < 1000, "y is below 1000");
    x = 2 * x;
    y++;
  }
  return 0;
}
