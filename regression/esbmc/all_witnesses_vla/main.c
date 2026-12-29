int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n > 1500 && n <= 1502);
  char a[n];
  __ESBMC_assume(a[1500] == 5);
  __ESBMC_assert(a[1500] == 5, "far");
  return 0;
}
