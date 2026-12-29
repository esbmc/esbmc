/* esbmc/esbmc#13298: x is not 4 fails on the fourth iteration, so discharging
   an earlier instance of it does not pass the claim. */
_Bool nondet_bool(void);

int main(void)
{
  int x = 0;
  while (nondet_bool())
  {
    x++;
    __ESBMC_assert(x < 2, "x below 2");
    __ESBMC_assert(x != 4, "x is not 4");
  }
  return 0;
}
