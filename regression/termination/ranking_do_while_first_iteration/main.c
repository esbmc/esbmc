extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = 1, y = __VERIFIER_nondet_int();
  do
  {
    y = y - x;
    x = 1;
  } while (y > 0);
  return 0;
}
