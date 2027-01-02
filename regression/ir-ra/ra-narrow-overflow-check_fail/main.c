/* Reducing a narrow result must not hide its overflow from the checks. */
double nondet_double(void);
signed char nondet_schar(void);
int main()
{
  _BitInt(8) a = nondet_schar(), b = nondet_schar(), c = nondet_schar();
  __ESBMC_assume(a >= 100 && b >= 100 && c <= -100);
  _BitInt(8) sum = a + b;
  _BitInt(8) difference = a - c;
  double d = nondet_double();
  __ESBMC_assume(d >= 200.0 && d <= 201.0);
  return (signed char)d;
}
