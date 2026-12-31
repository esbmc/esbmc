/* The first 1024 elements are fixed, so blocking only those called the set
   complete before all four witnesses were found. */
int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n > 1500 && n <= 1502);
  char a[n];
  for (int k = 0; k < 1024; k++)
    __ESBMC_assume(a[k] == 0);
  __ESBMC_assert(a[1500] < 5 || a[1500] > 6, "far");
  return 0;
}
