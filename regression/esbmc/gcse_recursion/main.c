static int fact(int n)
{
  if (n <= 1)
    return 1;
  return n * fact(n - 1);
}

int main(void)
{
  __ESBMC_assert(fact(3) == 6, "3!");
  return 0;
}
