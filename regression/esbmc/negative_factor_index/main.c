int nondet_int();

int main()
{
  int a[32] = {0};
  int i = nondet_int(), j = nondet_int();
  if (i != 1 || j != 2)
    return 0;
  a[4 * j + 1] = 5;
  // 5 * -3 + 24 is 9 as well.
  __ESBMC_assert(a[(4 * i + 1) * -3 + 24] == 5, "read back");
  return 0;
}
