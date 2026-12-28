/* The underflow-only flag claims SV-COMP's signed overflow property. */
int nondet_int();
int main(void)
{
  int a = nondet_int(), b = nondet_int();
  __ESBMC_assume(a < 0 && b > 0);
  int c = a - b;
  return c;
}
