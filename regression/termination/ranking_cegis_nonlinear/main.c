// The product is out of reach, but x + y does not depend on it.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = __VERIFIER_nondet_int(), y = __VERIFIER_nondet_int();
  int p = __VERIFIER_nondet_int();
  while (x > 0 || y > 0)
  {
    p = p * x;
    if (x > 0)
      x--;
    else
      y--;
  }
  return 0;
}
