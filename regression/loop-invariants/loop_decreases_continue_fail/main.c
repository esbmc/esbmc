int main()
{
  int n = nondet_int();
  __ESBMC_assume(n > 0 && n < 50);
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= n);
  __ESBMC_loop_decreases(n - i);
  while (i < n)
  {
    if (i == 3)
      continue;
    i++;
  }
  return 0;
}
