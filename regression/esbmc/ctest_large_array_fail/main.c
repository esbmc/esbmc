/* Reading all 2^40 elements of a for the test case ran out of memory. */
int main(void)
{
  char a[1UL << 40];
  __ESBMC_assert(a[1UL << 39] != 5, "middle");
  return 0;
}
