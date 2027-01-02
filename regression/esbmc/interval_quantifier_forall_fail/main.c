int main(void)
{
  int i = 0;
  _Bool r = __ESBMC_forall(&i, i == 0);
  __ESBMC_assert(r, "must fail");
  return 0;
}
