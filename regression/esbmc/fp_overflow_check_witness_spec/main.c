/* Floating-point overflow to infinity is not SV-COMP's signed overflow
 * property, so the witness keeps the error-call specification. */
double nondet_double();
int main(void)
{
  double a = nondet_double();
  __ESBMC_assume(a == a && a > -1e300 && a < 1e300);
  double c = a * a;
  return c > 0;
}
