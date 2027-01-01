int main()
{
  unsigned short u = 7;
  u %= -4;
  __ESBMC_assert(u != 3, "remainder");
  u = 40000, u /= -4;
  __ESBMC_assert(u == 0, "quotient");
  return 0;
}
