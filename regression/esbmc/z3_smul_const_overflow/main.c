int main()
{
  int i = -3;
  long long l = -3;
  __ESBMC_assert(i * 5 == -15 && -7 * i == 21, "");
  __ESBMC_assert(l * 5 == -15 && 5 * l * -1 == 15, "");
  return 0;
}
