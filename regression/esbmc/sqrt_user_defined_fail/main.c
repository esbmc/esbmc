double sqrt(double x)
{
  return x / 2;
}

int main(void)
{
  __ESBMC_assert(sqrt(16.0) == 4.0, "the program's sqrt returns 8");
  return 0;
}
