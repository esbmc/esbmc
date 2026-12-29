// The calls pass different bounds, so n has no single value.
int count(int n)
{
  int c = 0;
  for (int i = 0; i < n; i++)
    c++;
  return c;
}

int main(void)
{
  int first = count(2);
  __ESBMC_assert(first != 2 || count(4) != 4, "each call has its own bound");
  return 0;
}
