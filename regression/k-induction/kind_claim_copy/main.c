// The copy of a selected claim stays, and --claim 2 is the second claim.
int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0;
  while (nondet_int())
  {
    x += 3;
    y += 3;
  }
  __ESBMC_assert(x == 0, "never moved");
  __ESBMC_assert(x == y, "equal");
  return 0;
}
