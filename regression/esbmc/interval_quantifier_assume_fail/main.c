int main(void)
{
  int i = 1;
  __ESBMC_assume(__ESBMC_exists(&i, i == 3));
  __ESBMC_assert(0, "reachable");
  return 0;
}
