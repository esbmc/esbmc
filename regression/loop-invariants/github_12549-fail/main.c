int main(void)
{
  int x = 0;
  int y = 0;
  int *p = &x;
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3);
  while (i < 3)
  {
    p = (i == 1) ? &y : &x;
    *p = 5;
    i++;
  }
  __ESBMC_assert(y == 0, "y is untouched");
  return 0;
}
