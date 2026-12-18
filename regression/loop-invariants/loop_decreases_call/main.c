int remaining(int n, int i)
{
  return n - i;
}

int main()
{
  int n = 5;
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= n);
  __ESBMC_loop_decreases(remaining(n, i));
  while (i < n)
    i++;
  return 0;
}
