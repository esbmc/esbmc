int main(void)
{
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3);
  while (i < 3)
  {
    // One row, although the verification branch checks a copy of it.
    __ESBMC_assert(i < 3, "i is below 3");
    i++;
  }
  return 0;
}
