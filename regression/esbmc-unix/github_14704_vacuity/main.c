int main(void)
{
  int x;
  __ESBMC_assume(x > 0 && x < 0);
  __ESBMC_assert(x == 7, "vacuous");
  return 0;
}
