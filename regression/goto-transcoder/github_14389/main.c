// #14389: an overflow test computes no result, so its arithmetic is not
// checked for overflow; only the arithmetic it guards is.
unsigned long nondet_ulong(void);
int nondet_int(void);

int main(void)
{
  unsigned long a = nondet_ulong(), b = nondet_ulong();
  if (!__CPROVER_overflow_mult(a, b))
    a = a * b;
  if (!__CPROVER_overflow_plus(a, b))
    a = a + b;
  if (!__CPROVER_overflow_minus(a, b))
    a = a - b;

  int x = nondet_int(), y = nondet_int();
  if (!__CPROVER_overflow_mult(x, y))
    x = x * y;
  if (!__CPROVER_overflow_plus(x, y))
    x = x + y;
  if (!__CPROVER_overflow_minus(x, y))
    x = x - y;
  return 0;
}
