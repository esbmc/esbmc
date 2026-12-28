/* a[4] is an input only if n is 5. */
int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n == 4 || n == 5);
  char a[n];
  __ESBMC_assert(a[4] != 5, "last");
  return 0;
}
