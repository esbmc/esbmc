int main(void)
{
  int i = 0, j = 0;
  __ESBMC_assert(__ESBMC_forall(&i, __ESBMC_forall(&j, i == j)), "must fail");
  return 0;
}
