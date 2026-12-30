void f(int n)
{
  __ESBMC_assert(n >= 0 && n <= 500, "the range stays exact");
  if (n > 0)
    f(n - 1);
}

int main(void)
{
  f(500);
  return 0;
}
