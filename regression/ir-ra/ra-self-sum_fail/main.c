extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > 1e308 && x < 1.7e308);
  double s = x + x;
  __ESBMC_assert(s / 2.0 == x, "x + x overflows to infinity");
  return 0;
}
