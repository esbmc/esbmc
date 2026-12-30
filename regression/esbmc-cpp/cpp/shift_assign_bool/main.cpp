int main()
{
  bool b = true;
  b >>= 0;
  __ESBMC_assert(b, "shift by 0");
  b >>= 1;
  __ESBMC_assert(!b, "shift by 1");
  return 0;
}
