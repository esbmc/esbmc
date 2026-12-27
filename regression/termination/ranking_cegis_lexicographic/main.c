// x never increases; while it stays the same, y decreases.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = __VERIFIER_nondet_int(), y = __VERIFIER_nondet_int();
  while (x > 0 || y > 0)
  {
    if (y > 0)
      y--;
    else
    {
      x--;
      y = __VERIFIER_nondet_int();
    }
  }
  return 0;
}
