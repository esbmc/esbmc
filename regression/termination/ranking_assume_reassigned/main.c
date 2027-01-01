extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = __VERIFIER_nondet_int(), y = __VERIFIER_nondet_int();
  while (y > 0)
  {
    __ESBMC_assume(x > 0);
    y = y - x;
    x = __VERIFIER_nondet_int();
  }
  return 0;
}
