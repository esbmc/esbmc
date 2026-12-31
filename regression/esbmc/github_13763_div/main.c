int nondet_int(void);

int main(void)
{
  int a = 7, b = 1, c = 7, d = 1;
  while (nondet_int())
  {
    __ESBMC_assert(a == c && b == d, "equal operands");
    __ESBMC_assert(b == 0 || a / b == c / d, "equal quotients");
    __ESBMC_assert(b == 0 || a % b == c % d, "equal remainders");
    a = nondet_int();
    c = a;
    b = nondet_int();
    d = b;
  }
  return 0;
}
