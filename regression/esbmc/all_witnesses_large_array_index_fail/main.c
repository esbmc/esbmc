/* The element read depends on another one, so each witness lists its own. */
int main(void)
{
  unsigned a[1UL << 28];
  __ESBMC_assume(a[0] == 1000000 || a[0] == 2000000);
  __ESBMC_assert(a[a[0]] < 5 || a[a[0]] > 6, "indirect");
  return 0;
}
