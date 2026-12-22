/* In range, so no overflow claim fails. */
double nondet_double(void);
signed char nondet_schar(void);
int main()
{
  _BitInt(8) a = nondet_schar(), b = nondet_schar();
  __ESBMC_assume(a >= 50 && a <= 60 && b >= 50 && b <= 60);
  _BitInt(8) sum = a + b, difference = a - b;
  unsigned _BitInt(8) u = (unsigned char)nondet_schar();
  __ESBMC_assume(u == 130);
  signed char nested = (signed char)(u + u); /* 260 is reduced to 4 first */
  double d = nondet_double();
  __ESBMC_assume(d >= 100.0 && d <= 127.0);
  return (signed char)d;
}
