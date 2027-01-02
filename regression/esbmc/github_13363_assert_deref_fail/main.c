int main(void)
{
  int *p = 0;
  __ESBMC_assert(*p == 0, "dereference failure: not a memory error");
  return 0;
}
