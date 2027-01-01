// The assume holds where it stands, but x is 0 at every later loop head.
int main(void)
{
  int x = 1, y = 10;
  while (y > 0)
  {
    if (x > 0)
      y--;
    x = 1;
    __ESBMC_assume(x > 0);
    x = 0;
  }
  return 0;
}
