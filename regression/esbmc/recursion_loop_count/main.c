void f(int depth)
{
  for (int i = 0; i < 3; ++i)
  {
    if (depth == 0 && i == 2)
      f(1);
    __ESBMC_assert(i < 3, "in range");
  }
}

int main(void)
{
  f(0);
  return 0;
}
