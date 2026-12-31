int main()
{
  int a[10];
  int i;
  __ESBMC_loop_invariant(i >= 0 && i <= 10);
  __ESBMC_loop_decreases(10 - i);
  for (i = 0; i < 10; i++)
    a[i] = 0;
  return 0;
}
