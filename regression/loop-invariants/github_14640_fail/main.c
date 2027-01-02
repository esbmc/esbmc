int main(void)
{
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3);
  while (i < 3)
  {
    __ESBMC_assert(i != 2, "i is not 2");
    i++;
  }
  return 0;
}
