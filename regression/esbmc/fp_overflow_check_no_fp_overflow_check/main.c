/* --no-fp-overflow-check wins over --fp-overflow-check. */
double nondet_double();
int main(void)
{
  double a = nondet_double();
  __ESBMC_assume(a == a && a > -1e300 && a < 1e300);
  double c = a * a;
  return c > 0;
}
