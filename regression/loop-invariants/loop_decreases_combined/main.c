int main()
{
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 5);
  __ESBMC_loop_decreases(5 - i);
  while (i < 5)
    i++;
  return 0;
}
