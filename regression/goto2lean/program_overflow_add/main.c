int nondet_int(void);
unsigned nondet_uint(void);
int main(void) {
  int x = nondet_int(), y = nondet_int();
  unsigned a = nondet_uint(), b = nondet_uint();
  int s = x + y;
  unsigned u = a + b, q = a / b;
  return s + u;
}
