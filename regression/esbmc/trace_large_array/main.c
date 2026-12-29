int main(void)
{
  unsigned long n = 1UL << 40;
  char a[n];
  a[n - 1] = 1;
  __ESBMC_assert(a[n - 1] == 1, "last");
  return 0;
}
