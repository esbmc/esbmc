int main(void)
{
  int x, y;
  int n;
  __ESBMC_assume(n > 4000 && n <= 4001);
  int *a[n];
  __ESBMC_assert(a[4000] != &x && a[4000] != &y, "pointer");
  return 0;
}
