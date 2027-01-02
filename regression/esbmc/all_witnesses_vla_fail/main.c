/* A witness held the first 1024 elements of a, whatever n was, so it lacked
   a[1500] and the same input repeated. */
int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n > 1500 && n <= 1502);
  char a[n];
  __ESBMC_assert(a[1500] < 5 || a[1500] > 6, "far");
  return 0;
}
