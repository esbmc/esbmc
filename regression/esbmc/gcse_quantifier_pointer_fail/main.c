int main(void)
{
  int i = 3;
  void *q = &i;
  int c = i * 3 + 1;
  int d = i * 3 + 1;
  __ESBMC_assert(__ESBMC_forall(q, i * 3 + 1 == c), "must fail");
  return 0;
}
