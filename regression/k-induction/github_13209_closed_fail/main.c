/* esbmc/esbmc#13209: a violation at k = 1 does not keep the forward condition
   that closes at k = 4 from proving the bound checks. */
int a[4];

int rd(int i)
{
  return a[i];
}

int main(void)
{
  int n = rd(0);
  __ESBMC_assert(n == 1, "n is 1");
  for (int i = 0; i < 3; i++)
    rd(i);
  return 0;
}
