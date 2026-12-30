int nondet_int();

int main()
{
  int a[32] = {0};
  int i = nondet_int(), j = nondet_int();
  if (i < 0 || i > 1 || j < 0 || j > 7)
    return 0;
  a[4 * j + 1] = 5;
  // Both indexes are 9 for i == 1 and j == 2.
  __ESBMC_assert(a[(4 * i + 1) * -3 + 24] == 0, "not written");
  return 0;
}
