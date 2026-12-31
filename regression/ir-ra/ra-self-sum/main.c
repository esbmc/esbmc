extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x >= 0.0 && x <= 1.0);
  double s = x + x;
  __ESBMC_assert(s <= 2.0, "x + x stays within twice the bound");
  return 0;
}
