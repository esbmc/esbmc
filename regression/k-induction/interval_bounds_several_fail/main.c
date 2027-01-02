int nondet_int(void);
int a, b, c, d;

// Each variable in the assertion has a bound, and only the end of the function
// follows.
void check(void)
{
  __ESBMC_assert(a + b + c + d <= 39, "sum");
}

int main(void)
{
  a = nondet_int(), b = nondet_int(), c = nondet_int(), d = nondet_int();
  __ESBMC_assume(a >= 0 && a <= 10 && b >= 0 && b <= 10);
  __ESBMC_assume(c >= 0 && c <= 10 && d >= 0 && d <= 10);
  check();
  return 0;
}
