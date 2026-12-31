// #14389: the operands of an overflow test are evaluated, so they are checked.
unsigned long nondet_ulong(void);

int main(void)
{
  unsigned long a = nondet_ulong(), b = nondet_ulong();
  if (__CPROVER_overflow_mult(a + 1, b))
    return 1;
  return 0;
}
