extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = 3, y = __VERIFIER_nondet_int();
  do
  {
    if (x > 0)
      x--;
    y--;
  } while (y > 5);
  return 0;
}
