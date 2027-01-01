/* The index is symbolic, so the formula reads no fixed element of a. */
int main(void)
{
  int x[3];
  int i;
  char *a[2];
  __ESBMC_assume(i >= 0 && i < 2);
  __ESBMC_assume(a[0] == 0);
  __ESBMC_assert(a[i] != (char *)x + 1 && a[i] != (char *)x + 2, "pointer");
  return 0;
}
