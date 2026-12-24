/* --no-slice keeps the declaration of a in the trace; reading its 2^40
   elements back from the model ran out of memory. */
int main(void)
{
  unsigned long n = 1UL << 40;
  char a[n];
  a[n - 1] = 1;
  __ESBMC_assert(a[n - 1] == 2, "last");
  return 0;
}
