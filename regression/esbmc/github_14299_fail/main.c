int main()
{
  short s = 0;
  long long wide = (s -= 1u);
  __ESBMC_assert(wide != s, "short");

  int i = 0;
  wide = (i -= 1u);
  __ESBMC_assert(wide != i, "int");
  return 0;
}
