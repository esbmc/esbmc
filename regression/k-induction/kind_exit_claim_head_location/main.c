extern _Bool __VERIFIER_nondet_bool(void);
int main(void)
{
  unsigned int x = 0, y = 0;
  // The switch puts a LOCATION in the loop head.
  while (({
    switch (0)
    {
    default:;
    }
    __VERIFIER_nondet_bool();
  }))
  {
    x += 4;
    y = x;
  }
  __ESBMC_assert(x % 4 == 0, "x is a multiple of 4");
  __ESBMC_assert(y == x, "y follows x");
  return 0;
}
