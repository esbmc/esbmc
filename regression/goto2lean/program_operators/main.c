int nondet_int(void);
unsigned nondet_uint(void);
long long nondet_llong(void);
signed char nondet_schar(void);
_Bool nondet_bool(void);
int main(void) {
  int x = nondet_int(), y = nondet_int();
  unsigned a = nondet_uint(), b = nondet_uint();
  long long n = nondet_llong();
  signed char c = nondet_schar();
  _Bool p = nondet_bool(), q = nondet_bool();
  a = a / b;
  a = a % b;
  x = x / y;
  x = x % y;
  a = a << n;
  n = n >> x;
  a = a >> 3;
  a = (a & b) | (a ^ b);
  x = -x * ~y - y;
  x = c;
  a = a ? a : b;
  c = x;
  q = p == q;
  __ESBMC_assert(a > b, "unsigned");
  __ESBMC_assert(x <= y, "signed");
  __ESBMC_assert(p || q, "or");
  return 0;
}
