/* esbmc/esbmc#13265: only the assertion in never_called is unreached. The
   simplifier discharges "n is 4", and "i is below 5" needs a larger k. */
void never_called(int v)
{
  __ESBMC_assert(v > 0, "v is positive");
}

int main(void)
{
  int n = 4;
  __ESBMC_assert(n == 4, "n is 4");
  int i = 0;
  while (i < n)
  {
    i++;
    if (i > 1)
      __ESBMC_assert(i < 5, "i is below 5");
  }
  return 0;
}
