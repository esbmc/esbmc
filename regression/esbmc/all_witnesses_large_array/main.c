int main(void)
{
  char a[1UL << 40];
  __ESBMC_assume(a[1UL << 39] == 5);
  __ESBMC_assert(a[1UL << 39] == 5, "middle");
  return 0;
}
