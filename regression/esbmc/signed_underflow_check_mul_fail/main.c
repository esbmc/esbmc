/* A product of operands of opposite signs below INT_MIN. */
int nondet_int();
int main(void)
{
  int a = nondet_int(), b = nondet_int();
  __ESBMC_assume(a > 0 && b < 0);
  int c = a * b;
  return c;
}
