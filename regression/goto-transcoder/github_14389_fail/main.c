// #14389: the product is computed on the path where the test says it overflows.
unsigned long nondet_ulong(void);

int main(void)
{
  unsigned long a = nondet_ulong(), b = nondet_ulong();
  if (!__CPROVER_overflow_mult(a, b))
    return 0;
  unsigned long r = a * b;
  return 0;
}
