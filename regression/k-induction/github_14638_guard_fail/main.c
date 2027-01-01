/* esbmc/esbmc#14638 with SMT probes: the violations show at k = 4 and k = 5,
   after the inductive step proved the second assertion from the first. */
_Bool nondet_bool(void);

int main(void)
{
  int x = 0, y = 0, z = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(x < 3, "x is below 3");
    __ESBMC_assert(y == 0, "y stays 0");
    __ESBMC_assert(z == 0, "z stays 0");
    if (x >= 3)
      y = 1;
    x++;
  }
  return 0;
}
