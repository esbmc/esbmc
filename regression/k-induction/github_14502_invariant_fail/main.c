int main(void)
{
  int x = 0, y = 0;
  __ESBMC_loop_invariant(x >= 0 && x <= 50);
  while (x < 4)
  {
    __ESBMC_assert(y != 3, "y is not 3");
    x++;
    y++;
  }
  return 0;
}
