int nondet_int(void);
float nondet_float(void);

int main()
{
  int a = nondet_int();
  __ESBMC_assume(a >= -20 && a <= 20);
  int q = a / 3, r = a % 3;
  __ESBMC_assert(a == q * 3 + r, "division identity");
  __ESBMC_assert(r == 0 || (r < 0) == (a < 0), "remainder takes the dividend sign");
  __ESBMC_assert(a / -3 == -q && a % -3 == r, "negative divisor");

  float f = nondet_float();
  __ESBMC_assume(f >= 2.0f && f < 3.0f);
  __ESBMC_assert((int)f == 2 && (int)-f == -2, "float to int truncates");

  double d = a;
  __ESBMC_assert(d >= -20.0 && d - a == 0.0, "int to double is exact");
  return 0;
}
