// y > 0 is not checked before the first iteration, which sets x to 0.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = 1, y = __VERIFIER_nondet_int(), z;
  if (y > 0)
    return 0;
  do
  {
    z = 0;
    if (y <= 0)
    {
      x = 0;
      y = 10;
    }
    else
      y = y - x;
  } while (y > 0);
  return 0;
}
