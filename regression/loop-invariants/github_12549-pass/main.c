int main(void)
{
  int x = 0;
  int y = 0;
  int *p = &x;
  int i = 0;
  __ESBMC_loop_invariant(
    i >= 0 && i <= 3 && (x == 0 || x == 5) && (y == 0 || y == 5));
  while (i < 3)
  {
    p = (i == 1) ? &y : &x;
    *p = 5;
    i++;
  }
  __ESBMC_assert(y == 0 || y == 5, "y is 0 or 5");
  return 0;
}
