void f(int n)
{
  if (n)
    f(n - 1);
  else
    __ESBMC_assert(n == 1, "the recursion ends at 0");
}

int main(void)
{
  f(2);
  return 0;
}
