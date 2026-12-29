/* Reading a's element, a constant array of VLAs, threw an irep2 cast error. */
int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n == 2 || n == 3);
  char a[n][2][n];
  __ESBMC_assert(a[1][1][1] != 5, "3d");
  return 0;
}
