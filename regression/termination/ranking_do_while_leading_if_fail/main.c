// The loop is controlled by y, which it never changes, not by x > 0.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = 3, y = __VERIFIER_nondet_int();
  do
  {
    if (x > 0)
      x--;
  } while (y > 5);
  return 0;
}
