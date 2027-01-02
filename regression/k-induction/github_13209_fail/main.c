/* esbmc/esbmc#13209: the forward condition discharges the bound checks of
   rd(0) and then fails, so they are not proved: rd(4) violates one at k = 7. */
_Bool nondet_bool(void);
int a[4];

int rd(int i)
{
  return a[i];
}

int main(void)
{
  int n = rd(0);
  __ESBMC_assert(n == 1, "n is 1");
  int i = 0;
  while (nondet_bool())
  {
    if (i == 6)
      rd(4);
    i++;
  }
  return 0;
}
