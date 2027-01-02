/* The index is symbolic, and the array has no fixed size. */
int main(void)
{
  int x[3];
  int n, i;
  __ESBMC_assume(n > 4000 && n <= 4001 && i >= 3999 && i < n);
  char *a[n];
  __ESBMC_assume(a[3999] == 0);
  __ESBMC_assert(a[i] != (char *)x + 1 && a[i] != (char *)x + 2, "pointer");
  return 0;
}
