extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  double y = __VERIFIER_nondet_double();
  __ESBMC_assume(-8.0 <= x && x <= 8.0 && -8.0 <= y && y <= 8.0);
  __ESBMC_assert((x - y) / 2.0 <= 8.0, "half the difference");
  return 0;
}
