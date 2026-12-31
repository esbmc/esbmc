// The loop changes its own bound: it runs 2 times, not 4.
int count(int n)
{
  int c = 0;
  for (int i = 0; i < n; i++)
  {
    c++;
    if (i == 0)
      n = 2;
  }
  return c;
}

int main(void)
{
  __ESBMC_assert(count(4) != 2, "the loop ran twice");
  return 0;
}
