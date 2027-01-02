int main(void)
{
  int i = 0;
  void *q = &i;
  __ESBMC_assert(__ESBMC_forall(q, i == 0), "must fail");
  return 0;
}
