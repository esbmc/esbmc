int nondet_int(void);

int sqrt(int x)
{
  int r = 0;
  while ((r + 1) * (r + 1) <= x)
    r++;
  return r;
}

int main(void)
{
  int n = nondet_int();
  if (n < 9 || n > 15)
    return 0;
  __ESBMC_assert(sqrt(n) == 3, "integer square root");
  return 0;
}
