/* The reads have no single index, and there are too many elements to list. */
int main(void)
{
  char a[1UL << 20];
  unsigned long k;
  __ESBMC_assume(__ESBMC_forall(&k, k > 1 || a[k] == 5));
  __ESBMC_assert(a[0] != 5, "quantified");
  return 0;
}
