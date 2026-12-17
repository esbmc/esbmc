extern double __VERIFIER_nondet_double(void);
extern int __VERIFIER_nondet_int(void);
extern int __ESBMC_rounding_mode;

int main(void)
{
  /* z is -0.0 on the false arm of a ternary; the merge keeps its sign. */
  __ESBMC_rounding_mode = 0; /* ROUND_TO_EVEN, concrete */
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > 0.0);
  int c = __VERIFIER_nondet_int();
  double z = c ? 0.0 : -0.0;
  double r = x / z;
  /* r is -infinity there (IEEE 754), so the assertion fails. */
  __ESBMC_assert(
    r > 0.0, "ternary-merged -0.0 must still yield -infinity when divided into");
  return 0;
}
