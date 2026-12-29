// The bound changes through a pointer: the loop runs 2 times, not 4.
int count(int n)
{
  int c = 0;
  int *p = &n;
  *p = 2;
  for (int i = 0; i < n; i++)
    c++;
  return c;
}

int main(void)
{
  __ESBMC_assert(count(4) != 2, "the loop ran twice");
  return 0;
}
